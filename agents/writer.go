package agents

import (
	"context"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/toolrunner"
)

// WriterAgent produces polished, well-structured written content.
type WriterAgent struct {
	BaseAgent
}

// NewWriterAgent creates a new WriterAgent.
func NewWriterAgent(client *anthropic.Client) *WriterAgent {
	return &WriterAgent{
		BaseAgent: NewBaseAgent(client, RoleWriter),
	}
}

// Execute produces written content based on research and analysis.
func (a *WriterAgent) Execute(ctx context.Context, task AgentTask) AgentResult {
	fmt.Printf("[%s] Starting writing: %s\n", a.role, task.Description)

	// Define formatting tool
	type FormatInput struct {
		Content string `json:"content" jsonschema:"required,description=Content to format"`
		Style   string `json:"style" jsonschema:"required,description=Format style: markdown, plain, report, or executive_summary"`
	}

	type CheckReadabilityInput struct {
		Text string `json:"text" jsonschema:"required,description=Text to check for readability"`
	}

	formatTool, err := toolrunner.NewBetaToolFromJSONSchema(
		"format_content",
		"Format content into a specific style (markdown, plain, report, executive_summary)",
		func(ctx context.Context, input FormatInput) (anthropic.BetaToolResultBlockParamContentUnion, error) {
			result := fmt.Sprintf("[Content formatted as %s style - %d characters]",
				input.Style, len(input.Content))
			return anthropic.BetaToolResultBlockParamContentUnion{
				OfText: &anthropic.BetaTextBlockParam{Text: result},
			}, nil
		},
	)
	if err != nil {
		return AgentResult{TaskID: task.ID, Role: a.role, Success: false,
			Error: fmt.Sprintf("failed to create format tool: %v", err)}
	}

	readabilityTool, err := toolrunner.NewBetaToolFromJSONSchema(
		"check_readability",
		"Check content readability and suggest improvements for clarity and engagement",
		func(ctx context.Context, input CheckReadabilityInput) (anthropic.BetaToolResultBlockParamContentUnion, error) {
			score := len([]rune(input.Text)) / 100 % 30 + 70 // Simulated score 70-99
			result := fmt.Sprintf("Readability score: %d/100. Text flows well with clear structure.", score)
			return anthropic.BetaToolResultBlockParamContentUnion{
				OfText: &anthropic.BetaTextBlockParam{Text: result},
			}, nil
		},
	)
	if err != nil {
		return AgentResult{TaskID: task.ID, Role: a.role, Success: false,
			Error: fmt.Sprintf("failed to create readability tool: %v", err)}
	}

	systemPrompt := `You are a professional content writer. Your job is to transform
research findings and analytical insights into clear, engaging, and well-structured
written content. Focus on clarity, flow, and impact. Use the available tools to
ensure proper formatting and readability. Produce comprehensive reports that are
both informative and accessible to the target audience.`

	userMessage := fmt.Sprintf(`Write a comprehensive report on: %s

Based on the following research and analysis:
%s

Create a well-structured report with:
- Executive Summary
- Introduction
- Key Findings
- Analysis & Insights
- Conclusions
- Recommendations`, task.Description, task.Context)

	runner := a.client.Beta.Messages.NewToolRunner(
		[]anthropic.BetaTool{formatTool, readabilityTool},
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
			Error:   fmt.Sprintf("writing failed: %v", err),
		}
	}

	output := extractText(message.Content)
	fmt.Printf("[%s] Writing complete (%d chars)\n", a.role, len(output))

	return AgentResult{
		TaskID:  task.ID,
		Role:    a.role,
		Output:  output,
		Success: true,
	}
}
