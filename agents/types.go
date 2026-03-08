package agents

import (
	"context"

	"github.com/anthropics/anthropic-sdk-go"
)

// AgentRole defines the role of an agent in the multi-agent system.
type AgentRole string

const (
	RoleOrchestrator AgentRole = "orchestrator"
	RoleResearcher   AgentRole = "researcher"
	RoleAnalyst      AgentRole = "analyst"
	RoleWriter       AgentRole = "writer"
)

// AgentTask represents a task assigned to an agent.
type AgentTask struct {
	ID          string
	Description string
	Context     string
	AssignedTo  AgentRole
}

// AgentResult represents the output from an agent.
type AgentResult struct {
	TaskID  string
	Role    AgentRole
	Output  string
	Success bool
	Error   string
}

// Agent defines the interface for all agents in the system.
type Agent interface {
	Role() AgentRole
	Execute(ctx context.Context, task AgentTask) AgentResult
}

// BaseAgent provides shared fields and helpers for all agents.
type BaseAgent struct {
	client *anthropic.Client
	role   AgentRole
}

// NewBaseAgent creates a new BaseAgent.
func NewBaseAgent(client *anthropic.Client, role AgentRole) BaseAgent {
	return BaseAgent{client: client, role: role}
}

// Role returns the agent's role.
func (b BaseAgent) Role() AgentRole {
	return b.role
}
