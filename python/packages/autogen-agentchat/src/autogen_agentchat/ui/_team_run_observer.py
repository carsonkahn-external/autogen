"""TeamRunObserver: A structured observer for team execution that captures
timing, token usage, speaker transitions, and provides event callbacks for
debugging, logging, and building custom monitoring UIs.

Usage:

    from autogen_agentchat.ui import TeamRunObserver

    observer = TeamRunObserver()

    # Use as a drop-in replacement for run_stream consumption
    result = await observer.observe(team.run_stream(task="..."))

    # Access structured execution trace
    print(observer.summary())
    print(observer.speaker_transitions)  # who spoke after whom
    print(observer.total_tokens)         # aggregated token usage

    # Or use callbacks for real-time monitoring
    observer = TeamRunObserver(
        on_message=lambda msg: print(f"[{msg.source}] {msg.to_text()[:50]}"),
        on_speaker_change=lambda speakers: print(f"Next: {speakers}"),
        on_termination=lambda reason: print(f"Done: {reason}"),
    )
"""

import time
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

from autogen_core.models import RequestUsage

from ..base import Response, TaskResult
from ..messages import (
    BaseAgentEvent,
    BaseChatMessage,
    ModelClientStreamingChunkEvent,
    SelectSpeakerEvent,
    ThoughtEvent,
    ToolCallExecutionEvent,
)

T = TypeVar("T", bound=TaskResult | Response)

# Callback type aliases
MessageCallback = Callable[[BaseAgentEvent | BaseChatMessage], Any]
AsyncMessageCallback = Callable[[BaseAgentEvent | BaseChatMessage], Awaitable[Any]]
SpeakerChangeCallback = Callable[[List[str]], Any]
AsyncSpeakerChangeCallback = Callable[[List[str]], Awaitable[Any]]
TerminationCallback = Callable[[str | None], Any]
AsyncTerminationCallback = Callable[[str | None], Awaitable[Any]]


@dataclass
class AgentMetrics:
    """Aggregated metrics for a single agent within a team run."""

    name: str
    """The agent name."""

    message_count: int = 0
    """Number of messages produced by this agent."""

    prompt_tokens: int = 0
    """Total prompt tokens consumed by this agent."""

    completion_tokens: int = 0
    """Total completion tokens consumed by this agent."""

    tool_calls: int = 0
    """Number of tool call executions by this agent."""

    thoughts: int = 0
    """Number of thought events produced by this agent."""

    first_message_at: Optional[float] = None
    """Timestamp of the first message from this agent (seconds since observer start)."""

    last_message_at: Optional[float] = None
    """Timestamp of the last message from this agent (seconds since observer start)."""

    @property
    def total_tokens(self) -> int:
        """Total tokens (prompt + completion) consumed by this agent."""
        return self.prompt_tokens + self.completion_tokens


@dataclass
class TeamRunTrace:
    """A structured trace of a complete team run."""

    start_time: float = 0.0
    """Wall-clock start time (time.time())."""

    end_time: float = 0.0
    """Wall-clock end time (time.time())."""

    messages: List[BaseAgentEvent | BaseChatMessage] = field(default_factory=list)
    """All messages observed (excluding streaming chunks)."""

    speaker_transitions: List[Tuple[str, str]] = field(default_factory=list)
    """Ordered list of (from_speaker, to_speaker) transitions."""

    speaker_sequence: List[str] = field(default_factory=list)
    """Ordered list of speakers as they produced messages."""

    agent_metrics: Dict[str, AgentMetrics] = field(default_factory=dict)
    """Per-agent aggregated metrics, keyed by agent name."""

    total_prompt_tokens: int = 0
    """Total prompt tokens across all agents."""

    total_completion_tokens: int = 0
    """Total completion tokens across all agents."""

    stop_reason: Optional[str] = None
    """The reason the team run terminated."""

    error: Optional[str] = None
    """Error message if the run failed."""

    @property
    def duration_seconds(self) -> float:
        """Total duration of the team run in seconds."""
        if self.end_time == 0.0:
            return 0.0
        return self.end_time - self.start_time

    @property
    def total_tokens(self) -> int:
        """Total tokens (prompt + completion) across all agents."""
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def unique_speakers(self) -> List[str]:
        """Ordered unique list of agents that spoke during the run."""
        seen: set[str] = set()
        result: List[str] = []
        for speaker in self.speaker_sequence:
            if speaker not in seen:
                seen.add(speaker)
                result.append(speaker)
        return result

    @property
    def turn_count(self) -> int:
        """Number of speaker turns (transitions between different speakers)."""
        return len(self.speaker_transitions)

    def speaker_transition_counts(self) -> Dict[Tuple[str, str], int]:
        """Count how many times each speaker transition occurred.

        Returns:
            Dictionary mapping (from_speaker, to_speaker) to count.
        """
        counts: Dict[Tuple[str, str], int] = {}
        for transition in self.speaker_transitions:
            counts[transition] = counts.get(transition, 0) + 1
        return counts

    def messages_by_agent(self, agent_name: str) -> List[BaseAgentEvent | BaseChatMessage]:
        """Get all messages from a specific agent.

        Args:
            agent_name: The name of the agent to filter by.

        Returns:
            List of messages from the specified agent.
        """
        return [msg for msg in self.messages if msg.source == agent_name]


class TeamRunObserver:
    """Observes a team's run_stream and captures structured execution traces.

    This observer wraps the async generator from ``team.run_stream()`` and
    captures timing, token usage, speaker transitions, and provides event
    callbacks for real-time monitoring.

    It can be used for:
    - Debugging multi-agent interactions (who spoke when, what was the flow)
    - Aggregating token usage across agents
    - Building custom UIs that react to team events
    - Logging structured traces to observability backends
    - Analyzing speaker patterns and conversation dynamics

    Example:

    .. code-block:: python

        import asyncio
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_agentchat.ui import TeamRunObserver
        from autogen_ext.models.openai import OpenAIChatCompletionClient


        async def main() -> None:
            model_client = OpenAIChatCompletionClient(model="gpt-4o")
            agent1 = AssistantAgent("Researcher", model_client=model_client)
            agent2 = AssistantAgent("Writer", model_client=model_client)
            termination = MaxMessageTermination(6)
            team = RoundRobinGroupChat([agent1, agent2], termination_condition=termination)

            # Observe with real-time callbacks
            observer = TeamRunObserver(
                on_message=lambda msg: print(f"  [{msg.source}] {msg.to_text()[:80]}"),
                on_speaker_change=lambda s: print(f"  -> Next speakers: {s}"),
            )

            result = await observer.observe(
                team.run_stream(task="Write a haiku about multi-agent systems.")
            )

            # Print structured summary
            print(observer.summary())

            # Access the trace programmatically
            trace = observer.last_trace
            print(f"Total tokens: {trace.total_tokens}")
            print(f"Speaker flow: {' -> '.join(trace.speaker_sequence)}")
            for name, metrics in trace.agent_metrics.items():
                print(f"  {name}: {metrics.message_count} msgs, {metrics.total_tokens} tokens")


        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        on_message: Optional[Union[MessageCallback, AsyncMessageCallback]] = None,
        on_speaker_change: Optional[Union[SpeakerChangeCallback, AsyncSpeakerChangeCallback]] = None,
        on_termination: Optional[Union[TerminationCallback, AsyncTerminationCallback]] = None,
    ) -> None:
        """Initialize the observer with optional event callbacks.

        Args:
            on_message: Called for each non-streaming message observed.
                Can be sync or async.
            on_speaker_change: Called when the team selects new speaker(s).
                Receives a list of speaker names. Can be sync or async.
            on_termination: Called when the team run terminates.
                Receives the stop reason (or None). Can be sync or async.
        """
        self._on_message = on_message
        self._on_speaker_change = on_speaker_change
        self._on_termination = on_termination
        self._traces: List[TeamRunTrace] = []
        self._current_trace: Optional[TeamRunTrace] = None

    @property
    def last_trace(self) -> TeamRunTrace:
        """The trace from the most recent observe() call.

        Raises:
            ValueError: If observe() has not been called yet.
        """
        if not self._traces:
            raise ValueError("No traces available. Call observe() first.")
        return self._traces[-1]

    @property
    def traces(self) -> List[TeamRunTrace]:
        """All traces captured by this observer, in order."""
        return list(self._traces)

    @property
    def speaker_transitions(self) -> List[Tuple[str, str]]:
        """Speaker transitions from the most recent run. Shortcut for last_trace.speaker_transitions."""
        return self.last_trace.speaker_transitions

    @property
    def total_tokens(self) -> int:
        """Total tokens from the most recent run. Shortcut for last_trace.total_tokens."""
        return self.last_trace.total_tokens

    async def observe(
        self,
        stream: AsyncGenerator[BaseAgentEvent | BaseChatMessage | T, None],
    ) -> T:
        """Observe a team's run_stream, capturing a structured trace.

        This method consumes the stream (similar to Console()) and returns
        the final TaskResult or Response.

        Args:
            stream: The async generator from team.run_stream() or agent.on_messages_stream().

        Returns:
            The final TaskResult or Response from the stream.

        Raises:
            ValueError: If the stream does not produce a TaskResult or Response.
        """
        import asyncio
        import inspect

        trace = TeamRunTrace(start_time=time.time())
        self._current_trace = trace
        last_speaker: Optional[str] = None
        last_processed: Optional[T] = None

        try:
            async for message in stream:
                if isinstance(message, (TaskResult, Response)):
                    trace.end_time = time.time()
                    if isinstance(message, TaskResult):
                        trace.stop_reason = message.stop_reason
                    last_processed = message  # type: ignore
                    # Fire termination callback
                    if self._on_termination is not None:
                        stop_reason = message.stop_reason if isinstance(message, TaskResult) else None
                        if inspect.iscoroutinefunction(self._on_termination):
                            await self._on_termination(stop_reason)
                        else:
                            self._on_termination(stop_reason)
                    continue

                # Skip streaming chunks for trace purposes
                if isinstance(message, ModelClientStreamingChunkEvent):
                    continue

                # Record the message
                trace.messages.append(message)

                # Track speaker transitions
                source = message.source
                if source and source != last_speaker:
                    trace.speaker_sequence.append(source)
                    if last_speaker is not None:
                        trace.speaker_transitions.append((last_speaker, source))
                    last_speaker = source

                # Aggregate metrics
                metrics = trace.agent_metrics.get(source)
                if metrics is None:
                    metrics = AgentMetrics(name=source)
                    trace.agent_metrics[source] = metrics

                elapsed = time.time() - trace.start_time
                metrics.message_count += 1
                if metrics.first_message_at is None:
                    metrics.first_message_at = elapsed
                metrics.last_message_at = elapsed

                # Token usage
                if message.models_usage is not None:
                    metrics.prompt_tokens += message.models_usage.prompt_tokens
                    metrics.completion_tokens += message.models_usage.completion_tokens
                    trace.total_prompt_tokens += message.models_usage.prompt_tokens
                    trace.total_completion_tokens += message.models_usage.completion_tokens

                # Event-specific tracking
                if isinstance(message, ToolCallExecutionEvent):
                    metrics.tool_calls += 1
                elif isinstance(message, ThoughtEvent):
                    metrics.thoughts += 1
                elif isinstance(message, SelectSpeakerEvent):
                    # Fire speaker change callback
                    if self._on_speaker_change is not None:
                        speakers = message.content if isinstance(message.content, list) else [message.content]
                        if inspect.iscoroutinefunction(self._on_speaker_change):
                            await self._on_speaker_change(speakers)
                        else:
                            self._on_speaker_change(speakers)

                # Fire message callback
                if self._on_message is not None:
                    if inspect.iscoroutinefunction(self._on_message):
                        await self._on_message(message)
                    else:
                        self._on_message(message)

        except Exception as e:
            trace.end_time = time.time()
            trace.error = str(e)
            raise
        finally:
            if trace.end_time == 0.0:
                trace.end_time = time.time()
            self._traces.append(trace)
            self._current_trace = None

        if last_processed is None:
            raise ValueError("The stream did not produce a TaskResult or Response.")

        return last_processed

    def summary(self) -> str:
        """Generate a human-readable summary of the most recent team run.

        Returns:
            A formatted string summarizing the run's key metrics.
        """
        trace = self.last_trace
        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("TEAM RUN SUMMARY")
        lines.append("=" * 60)
        lines.append(f"Duration: {trace.duration_seconds:.2f}s")
        lines.append(f"Messages: {len(trace.messages)}")
        lines.append(f"Speakers: {', '.join(trace.unique_speakers)}")
        lines.append(f"Turns: {trace.turn_count}")
        lines.append(f"Total tokens: {trace.total_tokens} (prompt: {trace.total_prompt_tokens}, completion: {trace.total_completion_tokens})")
        if trace.stop_reason:
            lines.append(f"Stop reason: {trace.stop_reason}")
        if trace.error:
            lines.append(f"Error: {trace.error}")

        if trace.agent_metrics:
            lines.append("")
            lines.append("-" * 40)
            lines.append("PER-AGENT METRICS")
            lines.append("-" * 40)
            for name, metrics in trace.agent_metrics.items():
                lines.append(f"  {name}:")
                lines.append(f"    Messages: {metrics.message_count}")
                lines.append(f"    Tokens: {metrics.total_tokens} (prompt: {metrics.prompt_tokens}, completion: {metrics.completion_tokens})")
                if metrics.tool_calls > 0:
                    lines.append(f"    Tool calls: {metrics.tool_calls}")
                if metrics.thoughts > 0:
                    lines.append(f"    Thoughts: {metrics.thoughts}")

        if trace.speaker_transitions:
            lines.append("")
            lines.append("-" * 40)
            lines.append("SPEAKER FLOW")
            lines.append("-" * 40)
            lines.append(f"  {' -> '.join(trace.speaker_sequence)}")
            counts = trace.speaker_transition_counts()
            if len(counts) > 1:
                lines.append("")
                lines.append("  Transition counts:")
                for (from_s, to_s), count in sorted(counts.items(), key=lambda x: -x[1]):
                    lines.append(f"    {from_s} -> {to_s}: {count}")

        lines.append("=" * 60)
        return "\n".join(lines)

    def reset(self) -> None:
        """Clear all captured traces."""
        self._traces.clear()
        self._current_trace = None
