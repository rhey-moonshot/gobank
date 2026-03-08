package agents

import (
	"context"
	"fmt"
	"strings"

	"github.com/anthropics/anthropic-sdk-go"
)

// Orchestrator manages and coordinates multiple specialized agents.
type Orchestrator struct {
	client  *anthropic.Client
	agents  map[AgentRole]Agent
	history []AgentResult
}

// NewOrchestrator creates a new Orchestrator with all specialized agents.
func NewOrchestrator(client *anthropic.Client) *Orchestrator {
	o := &Orchestrator{
		client:  client,
		agents:  make(map[AgentRole]Agent),
		history: []AgentResult{},
	}

	// Register all specialized agents
	o.RegisterAgent(NewResearcherAgent(client))
	o.RegisterAgent(NewAnalystAgent(client))
	o.RegisterAgent(NewWriterAgent(client))

	return o
}

// RegisterAgent registers an agent with the orchestrator.
func (o *Orchestrator) RegisterAgent(agent Agent) {
	o.agents[agent.Role()] = agent
	fmt.Printf("[orchestrator] Registered agent: %s\n", agent.Role())
}

// Run executes the full multi-agent pipeline for a given topic.
func (o *Orchestrator) Run(ctx context.Context, topic string) (string, error) {
	fmt.Printf("\n[orchestrator] Starting multi-agent pipeline for topic: %s\n", topic)
	fmt.Println(strings.Repeat("=", 60))

	// Step 1: Research phase
	researchTask := AgentTask{
		ID:          "task-001",
		Description: topic,
		Context:     "Perform comprehensive research covering multiple perspectives",
		AssignedTo:  RoleResearcher,
	}

	researchResult := o.executeAgent(ctx, RoleResearcher, researchTask)
	if !researchResult.Success {
		return "", fmt.Errorf("research phase failed: %s", researchResult.Error)
	}

	// Step 2: Analysis phase (uses research output as context)
	analysisTask := AgentTask{
		ID:          "task-002",
		Description: topic,
		Context:     researchResult.Output,
		AssignedTo:  RoleAnalyst,
	}

	analysisResult := o.executeAgent(ctx, RoleAnalyst, analysisTask)
	if !analysisResult.Success {
		return "", fmt.Errorf("analysis phase failed: %s", analysisResult.Error)
	}

	// Step 3: Writing phase (uses both research and analysis)
	combinedContext := fmt.Sprintf("=== RESEARCH ===\n%s\n\n=== ANALYSIS ===\n%s",
		researchResult.Output, analysisResult.Output)

	writingTask := AgentTask{
		ID:          "task-003",
		Description: topic,
		Context:     combinedContext,
		AssignedTo:  RoleWriter,
	}

	writingResult := o.executeAgent(ctx, RoleWriter, writingTask)
	if !writingResult.Success {
		return "", fmt.Errorf("writing phase failed: %s", writingResult.Error)
	}

	// Step 4: Orchestrator synthesis
	fmt.Printf("\n[orchestrator] Synthesizing final output...\n")
	finalOutput, err := o.synthesize(ctx, topic, o.history)
	if err != nil {
		// Fall back to writer output if synthesis fails
		fmt.Printf("[orchestrator] Synthesis failed, using writer output: %v\n", err)
		return writingResult.Output, nil
	}

	return finalOutput, nil
}

// executeAgent runs a specific agent and records the result.
func (o *Orchestrator) executeAgent(ctx context.Context, role AgentRole, task AgentTask) AgentResult {
	agent, ok := o.agents[role]
	if !ok {
		return AgentResult{
			TaskID:  task.ID,
			Role:    role,
			Success: false,
			Error:   fmt.Sprintf("no agent registered for role: %s", role),
		}
	}

	fmt.Printf("\n[orchestrator] Delegating to %s agent...\n", role)
	result := agent.Execute(ctx, task)
	o.history = append(o.history, result)
	return result
}

// synthesize uses Claude to create a final cohesive summary from all agent outputs.
func (o *Orchestrator) synthesize(ctx context.Context, topic string, results []AgentResult) (string, error) {
	var summaryParts []string
	for _, r := range results {
		if r.Success {
			summaryParts = append(summaryParts,
				fmt.Sprintf("=== %s OUTPUT ===\n%s", strings.ToUpper(string(r.Role)), r.Output))
		}
	}

	prompt := fmt.Sprintf(`You are an orchestrator synthesizing outputs from multiple AI agents.
Topic: %s

Agent Outputs:
%s

Create a final, cohesive summary that:
1. Integrates insights from all agents
2. Highlights the most important findings
3. Presents a clear, actionable conclusion
4. Is concise yet comprehensive`, topic, strings.Join(summaryParts, "\n\n"))

	response, err := o.client.Messages.New(ctx, anthropic.MessageNewParams{
		Model:     anthropic.ModelClaudeOpus4_6,
		MaxTokens: 2048,
		Messages: []anthropic.MessageParam{
			anthropic.NewUserMessage(anthropic.NewTextBlock(prompt)),
		},
	})
	if err != nil {
		return "", err
	}

	if len(response.Content) == 0 {
		return "", fmt.Errorf("empty response from synthesis")
	}

	return response.Content[0].Text, nil
}

// extractText pulls plain text from beta message content blocks.
func extractText(content []anthropic.BetaContentBlockUnion) string {
	var parts []string
	for _, block := range content {
		if tb, ok := block.AsAny().(anthropic.BetaTextBlock); ok {
			parts = append(parts, tb.Text)
		}
	}
	return strings.Join(parts, "\n")
}
