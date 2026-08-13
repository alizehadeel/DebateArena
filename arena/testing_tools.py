import os
from tools import search_documents, query_dataset, web_search

def test_search_documents():
    print("=== search_documents ===")
    result = search_documents.invoke({"query": "should AI be regulated", "max_results": 2})
    print(result, "\n")

def test_query_dataset():
    print("=== query_dataset (basic) ===")
    print(query_dataset.invoke({"query": "compliance costs for startups"}), "\n")

    print("=== query_dataset (stance filter) ===")
    print(query_dataset.invoke({"query": "cost", "stance": "pro_regulation"}), "\n")

    print("=== query_dataset (no match -> suggestions) ===")
    print(query_dataset.invoke({"query": "unrelated xyz topic"}), "\n")

def test_web_search():
    print("=== web_search ===")
    if not os.getenv("TAVILY_API_KEY"):
        print("(no TAVILY_API_KEY set -- expecting graceful 'unavailable' message)")
    result = web_search.invoke({"query": "latest AI regulation news 2026", "max_results": 2})
    print(result, "\n")

if __name__ == "__main__":
    test_search_documents()
    test_query_dataset()
    test_web_search()