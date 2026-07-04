from pathlib import Path

import pytest
import yaml

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output


@pytest.fixture
def default_config():
    return yaml.safe_load(Path("src/minisweagent/config/default.yaml").read_text())["agent"]


def _submit(text: str) -> dict:
    return make_output("finish", [{"command": f"echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho '{text}'"}])


def test_resume_drops_exit_message_and_appends_feedback(default_config):
    first_agent = DefaultAgent(DeterministicModel(outputs=[_submit("first")]), LocalEnvironment(), **default_config)
    assert first_agent.run("initial task")["submission"] == "first\n"

    resumed_agent = DefaultAgent(DeterministicModel(outputs=[_submit("second")]), LocalEnvironment(), **default_config)
    assert resumed_agent.resume(first_agent.serialize(), "Verification failed. Continue working.")["submission"] == "second\n"

    assert resumed_agent.n_calls == 2
    assert resumed_agent.cost == 2.0
    assert [message["role"] for message in resumed_agent.messages].count("exit") == 1
    feedback_messages = [
        message for message in resumed_agent.messages if message.get("content") == "Verification failed. Continue working."
    ]
    assert len(feedback_messages) == 1
    assert feedback_messages[0]["role"] == "user"


def test_resume_rejects_empty_trajectory(default_config):
    agent = DefaultAgent(DeterministicModel(outputs=[]), LocalEnvironment(), **default_config)

    with pytest.raises(ValueError, match="empty trajectory"):
        agent.resume({"messages": []}, "Verification failed. Continue working.")
