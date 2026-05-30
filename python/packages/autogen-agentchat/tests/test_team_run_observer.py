"""Tests for TeamRunObserver utility."""

import asyncio
from typing import AsyncGenerator, List, Sequence
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogen_agentchat.base import Response, TaskResult
from autogen_agentchat.messages import (
    BaseAgentEvent,
    BaseChatMessage,
    SelectSpeakerEvent,
    TextMessage,
    ThoughtEvent,
    ToolCallExecutionEvent,
)
from autogen_agentchat.ui import AgentMetrics, TeamRunObserver, TeamRunTrace
from autogen_core.models import RequestUsage


async def _mock_stream(
    messages: List[BaseAgentEvent | BaseChatMessage],
    stop_reason: str = "test done",
) -> AsyncGenerator[BaseAgentEvent | BaseChatMessage | TaskResult, None]:
    """Create a mock stream that yields messages then a TaskResult."""
    for msg in messages:
        yield msg
    yield TaskResult(messages=messages, stop_reason=stop_reason)


@pytest.mark.asyncio
async def test_basic_observation() -> None:
    """Test that observer captures messages and produces a valid trace."""
    messages = [
        TextMessage(content="Hello", source="agent1"),
        TextMessage(content="World", source="agent2"),
        TextMessage(content="Done", source="agent1"),
    ]

    observer = TeamRunObserver()
    result = await observer.observe(_mock_stream(messages))

    assert isinstance(result, TaskResult)
    assert result.stop_reason == "test done"
    assert len(result.messages) == 3

    trace = observer.last_trace
    assert len(trace.messages) == 3
    assert trace.stop_reason == "test done"
    assert trace.error is None


@pytest.mark.asyncio
async def test_speaker_transitions() -> None:
    """Test that speaker transitions are tracked correctly."""
    messages = [
        TextMessage(content="A", source="alice"),
        TextMessage(content="B", source="bob"),
        TextMessage(content="C", source="alice"),
        TextMessage(content="D", source="charlie"),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    trace = observer.last_trace
    assert trace.speaker_sequence == ["alice", "bob", "alice", "charlie"]
    assert trace.speaker_transitions == [
        ("alice", "bob"),
        ("bob", "alice"),
        ("alice", "charlie"),
    ]
    assert trace.unique_speakers == ["alice", "bob", "charlie"]
    assert trace.turn_count == 3


@pytest.mark.asyncio
async def test_token_usage_aggregation() -> None:
    """Test that token usage is aggregated per agent and in total."""
    messages = [
        TextMessage(
            content="Hello",
            source="agent1",
            models_usage=RequestUsage(prompt_tokens=100, completion_tokens=50),
        ),
        TextMessage(
            content="Response",
            source="agent2",
            models_usage=RequestUsage(prompt_tokens=200, completion_tokens=80),
        ),
        TextMessage(
            content="Follow up",
            source="agent1",
            models_usage=RequestUsage(prompt_tokens=150, completion_tokens=60),
        ),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    trace = observer.last_trace
    assert trace.total_prompt_tokens == 450
    assert trace.total_completion_tokens == 190
    assert trace.total_tokens == 640

    agent1_metrics = trace.agent_metrics["agent1"]
    assert agent1_metrics.prompt_tokens == 250
    assert agent1_metrics.completion_tokens == 110
    assert agent1_metrics.total_tokens == 360
    assert agent1_metrics.message_count == 2

    agent2_metrics = trace.agent_metrics["agent2"]
    assert agent2_metrics.prompt_tokens == 200
    assert agent2_metrics.completion_tokens == 80
    assert agent2_metrics.total_tokens == 280
    assert agent2_metrics.message_count == 1


@pytest.mark.asyncio
async def test_tool_call_tracking() -> None:
    """Test that tool calls are counted per agent."""
    messages: List[BaseAgentEvent | BaseChatMessage] = [
        TextMessage(content="Let me search", source="agent1"),
        ToolCallExecutionEvent(
            content=[],
            source="agent1",
        ),
        ToolCallExecutionEvent(
            content=[],
            source="agent1",
        ),
        TextMessage(content="Found it", source="agent1"),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    trace = observer.last_trace
    assert trace.agent_metrics["agent1"].tool_calls == 2
    assert trace.agent_metrics["agent1"].message_count == 4


@pytest.mark.asyncio
async def test_thought_tracking() -> None:
    """Test that thought events are counted per agent."""
    messages: List[BaseAgentEvent | BaseChatMessage] = [
        ThoughtEvent(content="Thinking about this...", source="thinker"),
        ThoughtEvent(content="Another thought", source="thinker"),
        TextMessage(content="My conclusion", source="thinker"),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    trace = observer.last_trace
    assert trace.agent_metrics["thinker"].thoughts == 2
    assert trace.agent_metrics["thinker"].message_count == 3


@pytest.mark.asyncio
async def test_sync_callbacks() -> None:
    """Test that synchronous callbacks are invoked."""
    received_messages: List[BaseAgentEvent | BaseChatMessage] = []
    received_speakers: List[List[str]] = []
    received_terminations: List[str | None] = []

    messages: List[BaseAgentEvent | BaseChatMessage] = [
        TextMessage(content="Hello", source="agent1"),
        SelectSpeakerEvent(content=["agent2"], source="manager"),
        TextMessage(content="Hi", source="agent2"),
    ]

    observer = TeamRunObserver(
        on_message=lambda msg: received_messages.append(msg),
        on_speaker_change=lambda s: received_speakers.append(s),
        on_termination=lambda r: received_terminations.append(r),
    )
    await observer.observe(_mock_stream(messages))

    assert len(received_messages) == 3
    assert received_speakers == [["agent2"]]
    assert received_terminations == ["test done"]


@pytest.mark.asyncio
async def test_async_callbacks() -> None:
    """Test that async callbacks are invoked."""
    received_messages: List[BaseAgentEvent | BaseChatMessage] = []

    async def on_msg(msg: BaseAgentEvent | BaseChatMessage) -> None:
        received_messages.append(msg)

    messages = [
        TextMessage(content="Hello", source="agent1"),
        TextMessage(content="World", source="agent2"),
    ]

    observer = TeamRunObserver(on_message=on_msg)
    await observer.observe(_mock_stream(messages))

    assert len(received_messages) == 2


@pytest.mark.asyncio
async def test_multiple_traces() -> None:
    """Test that multiple observe() calls accumulate traces."""
    messages1 = [TextMessage(content="Run 1", source="agent1")]
    messages2 = [TextMessage(content="Run 2", source="agent2")]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages1, stop_reason="first"))
    await observer.observe(_mock_stream(messages2, stop_reason="second"))

    assert len(observer.traces) == 2
    assert observer.traces[0].stop_reason == "first"
    assert observer.traces[1].stop_reason == "second"
    assert observer.last_trace.stop_reason == "second"


@pytest.mark.asyncio
async def test_reset() -> None:
    """Test that reset clears all traces."""
    messages = [TextMessage(content="Hello", source="agent1")]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))
    assert len(observer.traces) == 1

    observer.reset()
    assert len(observer.traces) == 0

    with pytest.raises(ValueError):
        _ = observer.last_trace


@pytest.mark.asyncio
async def test_summary_output() -> None:
    """Test that summary() produces non-empty structured output."""
    messages = [
        TextMessage(
            content="Hello",
            source="agent1",
            models_usage=RequestUsage(prompt_tokens=10, completion_tokens=5),
        ),
        TextMessage(
            content="World",
            source="agent2",
            models_usage=RequestUsage(prompt_tokens=20, completion_tokens=10),
        ),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    summary = observer.summary()
    assert "TEAM RUN SUMMARY" in summary
    assert "agent1" in summary
    assert "agent2" in summary
    assert "SPEAKER FLOW" in summary
    assert "agent1 -> agent2" in summary


@pytest.mark.asyncio
async def test_duration_tracking() -> None:
    """Test that duration is tracked (non-zero for any real execution)."""
    messages = [TextMessage(content="Hello", source="agent1")]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    trace = observer.last_trace
    # Duration should be non-negative (could be very small)
    assert trace.duration_seconds >= 0


@pytest.mark.asyncio
async def test_transition_counts() -> None:
    """Test that speaker_transition_counts aggregates correctly."""
    messages = [
        TextMessage(content="A", source="alice"),
        TextMessage(content="B", source="bob"),
        TextMessage(content="C", source="alice"),
        TextMessage(content="D", source="bob"),
        TextMessage(content="E", source="alice"),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    counts = observer.last_trace.speaker_transition_counts()
    assert counts[("alice", "bob")] == 2
    assert counts[("bob", "alice")] == 2


@pytest.mark.asyncio
async def test_messages_by_agent() -> None:
    """Test filtering messages by agent name."""
    messages = [
        TextMessage(content="A1", source="alice"),
        TextMessage(content="B1", source="bob"),
        TextMessage(content="A2", source="alice"),
    ]

    observer = TeamRunObserver()
    await observer.observe(_mock_stream(messages))

    alice_msgs = observer.last_trace.messages_by_agent("alice")
    assert len(alice_msgs) == 2
    assert all(m.source == "alice" for m in alice_msgs)

    bob_msgs = observer.last_trace.messages_by_agent("bob")
    assert len(bob_msgs) == 1


@pytest.mark.asyncio
async def test_error_handling() -> None:
    """Test that errors during stream consumption are captured in the trace."""

    async def _failing_stream() -> AsyncGenerator[BaseAgentEvent | BaseChatMessage | TaskResult, None]:
        yield TextMessage(content="Before error", source="agent1")
        raise RuntimeError("Stream failed!")

    observer = TeamRunObserver()
    with pytest.raises(RuntimeError, match="Stream failed!"):
        await observer.observe(_failing_stream())

    # Trace should still be captured with error info
    trace = observer.last_trace
    assert trace.error == "Stream failed!"
    assert len(trace.messages) == 1
    assert trace.duration_seconds >= 0
