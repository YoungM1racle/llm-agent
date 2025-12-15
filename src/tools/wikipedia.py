"""
Wikipedia Tool - Uses Wikipedia API (free, no API key needed)
"""

import requests
from typing import Optional


def search_wikipedia(query: str, num_results: int = 3) -> dict:
    """
    Search Wikipedia for articles matching the query.
    
    Args:
        query: Search query
        num_results: Number of results to return
    
    Returns:
        Dictionary with search results
    """
    try:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": num_results,
            "format": "json"
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data.get("query", {}).get("search", []):
            # Clean up snippet by removing HTML tags
            snippet = item.get("snippet", "")
            snippet = snippet.replace("<span class=\"searchmatch\">", "").replace("</span>", "")
            snippet = snippet.replace("&quot;", '"').replace("&amp;", "&")
            
            results.append({
                "title": item.get("title", ""),
                "snippet": snippet,
                "page_id": item.get("pageid", "")
            })
        
        return {"query": query, "results": results}
        
    except Exception as e:
        return {"error": f"Wikipedia search failed: {str(e)}"}


def get_wikipedia_summary(title: str) -> dict:
    """
    Get the summary/introduction of a Wikipedia article.
    
    Args:
        title: Wikipedia article title
    
    Returns:
        Dictionary with article summary
    """
    try:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "titles": title,
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "format": "json"
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        pages = data.get("query", {}).get("pages", {})
        for page_id, page_data in pages.items():
            if page_id != "-1":
                extract = page_data.get("extract", "No summary available")
                # Truncate if too long
                if len(extract) > 2000:
                    extract = extract[:2000] + "..."
                return {
                    "title": page_data.get("title", title),
                    "summary": extract,
                    "page_id": page_id
                }
        
        return {"error": f"Wikipedia article '{title}' not found"}
        
    except Exception as e:
        return {"error": f"Failed to get Wikipedia summary: {str(e)}"}


def format_wikipedia_search(search_data: dict) -> str:
    """Format Wikipedia search results into a readable string."""
    if "error" in search_data:
        return f"Wikipedia Error: {search_data['error']}"
    
    output = f"Wikipedia search results for '{search_data.get('query', '')}':\n\n"
    for i, result in enumerate(search_data.get("results", []), 1):
        output += f"{i}. {result['title']}\n"
        output += f"   {result['snippet']}\n\n"
    
    return output


def format_wikipedia_summary(summary_data: dict) -> str:
    """Format Wikipedia summary into a readable string."""
    if "error" in summary_data:
        return f"Wikipedia Error: {summary_data['error']}"
    
    output = f"Wikipedia: {summary_data.get('title', 'Unknown')}\n\n"
    output += summary_data.get("summary", "No summary available")
    return output


if __name__ == "__main__":
    # Test search
    search_result = search_wikipedia("Tokyo")
    print(format_wikipedia_search(search_result))
    print("\n" + "="*50 + "\n")
    
    # Test summary
    summary_result = get_wikipedia_summary("Tokyo")
    print(format_wikipedia_summary(summary_result))
