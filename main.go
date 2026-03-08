package main

import (
	"context"
	"fmt"
	"os"
	"strings"

	"ai-multi-agent/agents"

	"github.com/anthropics/anthropic-sdk-go"
)

func main() {
	// Get topic from command-line args or use a default
	topic := "The impact of artificial intelligence on software development productivity"
	if len(os.Args) > 1 {
		topic = strings.Join(os.Args[1:], " ")
	}

	// Initialize Anthropic client (uses ANTHROPIC_API_KEY env var)
	client := anthropic.NewClient()

	// Create orchestrator with all specialized agents
	orchestrator := agents.NewOrchestrator(&client)

	fmt.Printf("\nAI Multi-Agent System\n")
	fmt.Printf("=====================\n")
	fmt.Printf("Topic: %s\n\n", topic)

	// Run the multi-agent pipeline
	ctx := context.Background()
	result, err := orchestrator.Run(ctx, topic)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	// Print final result
	fmt.Printf("\n%s\n", strings.Repeat("=", 60))
	fmt.Printf("FINAL REPORT\n")
	fmt.Printf("%s\n\n", strings.Repeat("=", 60))
	fmt.Println(result)
}
