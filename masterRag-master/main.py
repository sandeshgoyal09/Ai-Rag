import argparse
from config import Config
from ingest import PDFIngestionPipeline
from retriever import run_agent


def main():
    Config.validate()

    parser = argparse.ArgumentParser(description="MasterRAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Ingest Command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a PDF file")
    ingest_parser.add_argument("file", help="Path to PDF file")
    ingest_parser.add_argument("--user-id", required=True, help="User ID for document ownership")
    ingest_parser.add_argument("--context", type=int, default=3, help="Context size lines")

    # Query Command
    query_parser = subparsers.add_parser("query", help="Ask a question")
    query_parser.add_argument("question", help="Question text")
    query_parser.add_argument("--user-id", required=True, help="User ID for scoped retrieval")

    args = parser.parse_args()

    if args.command == "ingest":
        print(f"🚀 Starting ingestion for: {args.file}")
        try:
            pipeline = PDFIngestionPipeline()
            pipeline.process_pdf(args.file, user_id=args.user_id, context_size=args.context)
            print("✅ Ingestion complete.")
        except Exception as e:
            print(f"❌ Ingestion failed: {e}")

    elif args.command == "query":
        print(f"🤖 Searching for: {args.question}")
        try:
            result = run_agent(args.question, user_id=args.user_id)
            print("\n" + "=" * 50 + "\n")
            print("ANSWER:\n")
            print(result["answer"])
            print("\n" + "=" * 50 + "\n")
        except Exception as e:
            print(f"❌ Query failed: {e}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
