package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
)

const ollamaURL = "http://localhost:11434/api/embeddings"
const embeddingModel = "all-minilm"
const confidenceThreshold float64 = 0.2

var intents = map[string][]string{
	"weather": {
		"what's the weather",
		"is it going to rain today?",
		"get the forecast",
		"what's the temperature",
		"τι καιρό θα κάνει αύριο;",
	},
	"music": {
		"play me some music",
		"put on a song",
		"I want to listen to lofi beats",
		"play artist radio",
		"Παίξε λίγη μουσική",
		"Βάλε κάτι να γουστάρουμε",
		"Βάλε μουσική",
	},
	"chat": {
		"chat with the user",
		"tell me a joke",
		"what's up?",
		"who was the first president?",
		"answer a question",
		"τι χαμπάρια;",
		"πες κάτι",
		"πες κανα νέο",
	},
}

var intentEmbeddings = make(map[string][][]float64) 
var intentList = []string{}

type ollamaRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
}

type ollamaResponse struct {
	Embedding []float64 `json:"embedding"`
}

func getEmbedding(prompt string) ([]float64, error) {
	reqBody, err := json.Marshal(ollamaRequest{
		Model:  embeddingModel,
		Prompt: prompt,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	resp, err := http.Post(ollamaURL, "application/json", bytes.NewBuffer(reqBody))
	if err != nil {
		return nil, fmt.Errorf("failed to call Ollama API: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Ollama API returned non-200 status: %s", resp.Status)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read response body: %w", err)
	}

	var ollamaResp ollamaResponse
	if err := json.Unmarshal(body, &ollamaResp); err != nil {
		return nil, fmt.Errorf("failed to unmarshal response: %w", err)
	}

	return ollamaResp.Embedding, nil
}

func cosineSimilarity(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("vectors have different lengths")
	}

	var dotProduct, magA, magB float64
	for i := range a {
		dotProduct += a[i] * b[i]
		magA += a[i] * a[i]
		magB += b[i] * b[i]
	}

	if magA == 0 || magB == 0 {
		return 0, fmt.Errorf("zero magnitude vector")
	}

	return dotProduct / (math.Sqrt(magA) * math.Sqrt(magB)), nil
}

func routeIntent(userPrompt string) (string, float64) {
    promptEmbedding, err := getEmbedding(userPrompt)
    if err != nil {
        log.Printf("Error getting prompt embedding: %v", err)
        return "error", 0
    }

    bestIntent := "unknown"
    var bestScore  = -1.0

    for intentKey, embeddingList := range intentEmbeddings {
        
        for _, intentEmbedding := range embeddingList {
            
            score, err := cosineSimilarity(promptEmbedding, intentEmbedding)
            if err != nil {
                continue 
            }

            if score > bestScore {
                bestScore = score
                bestIntent = intentKey
            }
        }
    }

    if bestScore < confidenceThreshold {
        return "unknown", bestScore
    }

    return bestIntent, bestScore
}

func main() {
	log.Println("Setting up intent embeddings...")
	for key, exampleList := range intents {
		var embeddingList [][]float64

		log.Printf("-> Embedding intent: %s", key)
		for _, example := range exampleList {
			embedding, err := getEmbedding(example)
			if err != nil {
				log.Fatalf("Failed to create embedding for example '%s': %v", example, err)
			}
			embeddingList = append(embeddingList, embedding)
		}

		intentEmbeddings[key] = embeddingList
	}
	log.Println("Intent setup complete.")

	reader := bufio.NewReader(os.Stdin)
	fmt.Println("Router is ready. Type 'exit' to quit.")

	for {
		fmt.Print("You: ")
		prompt, _ := reader.ReadString('\n')
		prompt = prompt[:len(prompt)-1]

		if prompt == "exit" {
			break
		}

		intent, score := routeIntent(prompt)
		fmt.Printf("Intent: **%s** (Score: %.4f)\n", intent, score)
		fmt.Println("---")

		switch intent {
		case "weather":
			fmt.Printf("[Action]: Calling weather function for... '%s'\n\n", prompt)
		case "music":
			fmt.Printf("[Action]: Calling music function for... '%s'\n\n", prompt)
		case "chat":
			fmt.Printf("[Action]: Sending to chat API... '%s'\n\n", prompt)
		default:
			fmt.Printf("[Action]: No clear intent found.\n\n")
		}
	}
}
