package agents

import (
	"context"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/toolrunner"
)

// AnalystAgent analyzes data and research findings to extract insights.
type AnalystAgent struct {
	BaseAgent
}

// NewAnalystAgent creates a new AnalystAgent.
func NewAnalystAgent(client *anthropic.Client) *AnalystAgent {
	return &AnalystAgent{
		BaseAgent: NewBaseAgent(client, RoleAnalyst),
	}
}

// Execute performs analysis on the research provided in the task.
func (a *AnalystAgent) Execute(ctx context.Context, task AgentTask) AgentResult {
	fmt.Printf("[%s] Starting analysis: %s\n", a.role, task.Description)

	// Define analysis tools
	type CalculateInput struct {
		Expression string `json:"expression" jsonschema:"required,description=Mathematical or logical expression to evaluate"`
	}

	type CompareInput struct {
		ItemA      string `json:"item_a" jsonschema:"required,description=First item to compare"`
		ItemB      string `json:"item_b" jsonschema:"required,description=Second item to compare"`
		Dimensions string `json:"dimensions" jsonschema:"description=Dimensions or criteria for comparison"`
	}

	calcTool, err := toolrunner.NewBetaToolFromJSONSchema(
		"calculate",
		"Evaluate mathematical or logical expressions to support analysis",
		func(ctx context.Context, input CalculateInput) (anthropic.BetaToolResultBlockParamContentUnion, error) {
			result := fmt.Sprintf("Expression '%s' evaluated: [result would be computed here]", input.Expression)
			return anthropic.BetaToolResultBlockParamContentUnion{
				OfText: &anthropic.BetaTextBlockParam{Text: result},
			}, nil
		},
	)
	if err != nil {
		return AgentResult{TaskID: task.ID, Role: a.role, Success: false,
			Error: fmt.Sprintf("failed to create calculate tool: %v", err)}
	}

	compareTool, err := toolrunner.NewBetaToolFromJSONSchema(
		"compare",
		"Compare two items across specified dimensions to support analytical conclusions",
		func(ctx context.Context, input CompareInput) (anthropic.BetaToolResultBlockParamContentUnion, error) {
			result := fmt.Sprintf("Comparison of '%s' vs '%s' on dimensions '%s': [structured comparison]",
				input.ItemA, input.ItemB, input.Dimensions)
			return anthropic.BetaToolResultBlockParamContentUnion{
				OfText: &anthropic.BetaTextBlockParam{Text: result},
			}, nil
		},
	)
	if err != nil {
		return AgentResult{TaskID: task.ID, Role: a.role, Success: false,
			Error: fmt.Sprintf("failed to create compare tool: %v", err)}
	}

	systemPrompt := `You are an expert analytical agent. Your job is to critically analyze
research findings and data to extract meaningful insights, identify patterns, spot gaps,
and draw evidence-based conclusions. Use available tools to support your analysis.
Structure your output with: Key Findings, Critical Analysis, Patterns & Trends, and Recommendations.`

	userMessage := fmt.Sprintf(`Analyze the following research findings for the topic: %s

Research Data:
%s

Provide a thorough analytical breakdown with actionable insights.`, task.Description, task.Context)

	runner := a.client.Beta.Messages.NewToolRunner(
		[]anthropic.BetaTool{calcTool, compareTool},
		anthropic.BetaToolRunnerParams{
			BetaMessageNewParams: anthropic.BetaMessageNewParams{
				Model:     anthropic.ModelClaudeOpus4_6,
				MaxTokens: 4096,
				System: []anthropic.BetaTextBlockParam{{Text: systemPrompt}},
				Messages: []anthropic.BetaMessageParam{
					anthropic.NewBetaUserMessage(anthropic.NewBetaTextBlock(userMessage)),
				},
			},
			MaxIterations: 5,
		},
	)

	message, err := runner.RunToCompletion(ctx)
	if err != nil {
		return AgentResult{
			TaskID:  task.ID,
			Role:    a.role,
			Success: false,
			Error:   fmt.Sprintf("analysis failed: %v", err),
		}
	}

	output := extractText(message.Content)
	fmt.Printf("[%s] Analysis complete (%d chars)\n", a.role, len(output))

	return AgentResult{
		TaskID:  task.ID,
		Role:    a.role,
		Output:  output,
		Success: true,
	}
}
