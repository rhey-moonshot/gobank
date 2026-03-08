package agents

import (
	"context"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/toolrunner"
)

// ResearcherAgent gathers and synthesizes information on a given topic.
type ResearcherAgent struct {
	BaseAgent
}

// NewResearcherAgent creates a new ResearcherAgent.
func NewResearcherAgent(client *anthropic.Client) *ResearcherAgent {
	return &ResearcherAgent{
		BaseAgent: NewBaseAgent(client, RoleResearcher),
	}
}

// Execute performs research on the given task topic.
func (a *ResearcherAgent) Execute(ctx context.Context, task AgentTask) AgentResult {
	fmt.Printf("[%s] Starting research: %s\n", a.role, task.Description)

	// Define search tool for simulating research
	type SearchInput struct {
		Query    string `json:"query" jsonschema:"required,description=The search query to research"`
		MaxItems int    `json:"max_items" jsonschema:"description=Maximum number of results to return"`
	}

	searchTool, err := toolrunner.NewBetaToolFromJSONSchema(
		"web_search",
		"Search for information on a topic and return relevant findings",
		func(ctx context.Context, input SearchInput) (anthropic.BetaToolResultBlockParamContentUnion, error) {
			// Simulated search results based on query
			results := simulateSearch(input.Query, input.MaxItems)
			return anthropic.BetaToolResultBlockParamContentUnion{
				OfText: &anthropic.BetaTextBlockParam{Text: results},
			}, nil
		},
	)
	if err != nil {
		return AgentResult{
			TaskID:  task.ID,
			Role:    a.role,
			Success: false,
			Error:   fmt.Sprintf("failed to create search tool: %v", err),
		}
	}

	systemPrompt := `You are a thorough research agent. Your job is to gather comprehensive
information on topics using the web_search tool. Search for multiple angles and perspectives.
Synthesize findings into a clear, structured research summary.`

	userMessage := fmt.Sprintf("Research the following topic thoroughly: %s\n\nContext: %s",
		task.Description, task.Context)

	runner := a.client.Beta.Messages.NewToolRunner(
		[]anthropic.BetaTool{searchTool},
		anthropic.BetaToolRunnerParams{
			BetaMessageNewParams: anthropic.BetaMessageNewParams{
				Model:     anthropic.ModelClaudeOpus4_6,
				MaxTokens: 4096,
				System:    []anthropic.BetaTextBlockParam{{Text: systemPrompt}},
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
			Error:   fmt.Sprintf("research failed: %v", err),
		}
	}

	output := extractText(message.Content)
	fmt.Printf("[%s] Research complete (%d chars)\n", a.role, len(output))

	return AgentResult{
		TaskID:  task.ID,
		Role:    a.role,
		Output:  output,
		Success: true,
	}
}

// simulateSearch returns mock search results for demonstration.
func simulateSearch(query string, maxItems int) string {
	if maxItems <= 0 {
		maxItems = 3
	}
	return fmt.Sprintf(`Search results for "%s":

1. Recent studies show significant developments in this area, with experts noting
   key trends emerging over the past year.

2. Industry leaders have published comprehensive reports highlighting challenges
   and opportunities, emphasizing the importance of data-driven approaches.

3. Academic research from top universities provides foundational insights,
   including methodologies and best practices widely adopted in the field.

Note: These are %d simulated results for demonstration purposes.`, query, maxItems)
}
