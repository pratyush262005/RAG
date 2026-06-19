import requests
import sys

# Minimum cosine similarity score to consider a result relevant.
# Qdrant scores are in [0, 1] — below this threshold we say "not found".
RELEVANCE_THRESHOLD = 0.40

def main():
    url = "http://localhost:8000/ask"

    # Verify the server is running
    try:
        requests.get("http://localhost:8000/health", timeout=3)
    except Exception:
        print("The API server is not running on http://localhost:8000.")
        print("Start it with: .\\myvenv\\Scripts\\python -m uvicorn rag_faq.main:app --port 8000")
        sys.exit(1)

    print("=========================================================")
    print(" RAG FAQ Chat Client (Press Ctrl+C to exit)              ")
    print("=========================================================")

    while True:
        try:
            question = input("\nAsk a Question: ").strip()
            if not question:
                continue

            payload = {"question": question, "top_k": 1}

            try:
                response = requests.post(url, json=payload, timeout=30)
            except requests.exceptions.ConnectionError:
                print("Could not reach the server. Is it still running?")
                continue
            except requests.exceptions.Timeout:
                print("The server took too long to respond. Please try again.")
                continue

            if response.status_code == 200:
                data = response.json()

                # Check for a server-side "not found" message embedded in results
                if data.get("not_found"):
                    print("Sorry, I could not find a relevant answer to your question.")
                    continue

                results = data.get("results", [])
                if not results:
                    print("Sorry, I could not find a relevant answer to your question.")
                    continue

                best = results[0]
                score = best.get("score", 0.0)

                # Filter by relevance threshold
                if score < RELEVANCE_THRESHOLD:
                    print("Sorry, I could not find a relevant answer to your question.")
                    continue

                print("-" * 57)
                print(f"Match:     {best['question']}")
                print(f"Answer:    {best['answer']}")
                print(f"Relevance: {score:.0%}")
                print("-" * 57)

            elif response.status_code == 503:
                print("The server is not ready yet. Please wait a moment and try again.")
            elif response.status_code == 500:
                print("Something went wrong on the server. Please try again.")
            else:
                print(f"Unexpected response ({response.status_code}). Please try again.")

        except KeyboardInterrupt:
            print("\nExited chat client.")
            break
        except Exception:
            print("Something went wrong. Please try again.")

if __name__ == "__main__":
    main()
