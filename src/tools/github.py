"""
GitHub Tool - Uses GitHub REST API (free, no API key needed for basic operations)
"""

import requests
from typing import Optional


def search_github_repos(query: str, num_results: int = 5) -> dict:
    """
    Search GitHub repositories.
    
    Args:
        query: Search query (can include language filters like "rust language:rust")
        num_results: Number of results to return
    
    Returns:
        Dictionary with repository information
    """
    try:
        url = "https://api.github.com/search/repositories"
        params = {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": num_results
        }
        headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "Python-Agent"
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for repo in data.get("items", [])[:num_results]:
            results.append({
                "name": repo.get("full_name", ""),
                "description": repo.get("description", "No description"),
                "stars": repo.get("stargazers_count", 0),
                "language": repo.get("language", "Unknown"),
                "url": repo.get("html_url", ""),
                "topics": repo.get("topics", [])[:5]
            })
        
        return {"query": query, "total_count": data.get("total_count", 0), "results": results}
        
    except Exception as e:
        return {"error": f"GitHub search failed: {str(e)}"}


def get_repo_info(owner: str, repo: str) -> dict:
    """
    Get detailed information about a specific repository.
    
    Args:
        owner: Repository owner
        repo: Repository name
    
    Returns:
        Dictionary with repository details
    """
    try:
        url = f"https://api.github.com/repos/{owner}/{repo}"
        headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "Python-Agent"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        return {
            "name": data.get("full_name", ""),
            "description": data.get("description", "No description"),
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "language": data.get("language", "Unknown"),
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
            "open_issues": data.get("open_issues_count", 0),
            "topics": data.get("topics", []),
            "url": data.get("html_url", ""),
            "homepage": data.get("homepage", "")
        }
        
    except Exception as e:
        return {"error": f"Failed to get repo info: {str(e)}"}


def get_repo_readme(owner: str, repo: str) -> dict:
    """
    Get the README content of a repository.
    
    Args:
        owner: Repository owner
        repo: Repository name
    
    Returns:
        Dictionary with README content
    """
    try:
        url = f"https://api.github.com/repos/{owner}/{repo}/readme"
        headers = {
            "Accept": "application/vnd.github.v3.raw",
            "User-Agent": "Python-Agent"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        content = response.text
        
        # Truncate if too long
        if len(content) > 3000:
            content = content[:3000] + "\n\n[README truncated...]"
        
        return {"repo": f"{owner}/{repo}", "readme": content}
        
    except Exception as e:
        return {"error": f"Failed to get README: {str(e)}"}


def format_github_search(search_data: dict) -> str:
    """Format GitHub search results into a readable string."""
    if "error" in search_data:
        return f"GitHub Error: {search_data['error']}"
    
    output = f"GitHub search results for '{search_data.get('query', '')}' ({search_data.get('total_count', 0)} total):\n\n"
    for i, repo in enumerate(search_data.get("results", []), 1):
        output += f"{i}. {repo['name']} ⭐ {repo['stars']}\n"
        output += f"   Language: {repo['language']}\n"
        output += f"   {repo['description']}\n"
        output += f"   URL: {repo['url']}\n\n"
    
    return output


def format_repo_info(repo_data: dict) -> str:
    """Format repository info into a readable string."""
    if "error" in repo_data:
        return f"GitHub Error: {repo_data['error']}"
    
    output = f"Repository: {repo_data.get('name', 'Unknown')}\n\n"
    output += f"Description: {repo_data.get('description', 'No description')}\n"
    output += f"Language: {repo_data.get('language', 'Unknown')}\n"
    output += f"Stars: {repo_data.get('stars', 0)} | Forks: {repo_data.get('forks', 0)}\n"
    output += f"Open Issues: {repo_data.get('open_issues', 0)}\n"
    output += f"Topics: {', '.join(repo_data.get('topics', [])) or 'None'}\n"
    output += f"URL: {repo_data.get('url', '')}\n"
    
    return output


if __name__ == "__main__":
    # Test search
    search_result = search_github_repos("rust beginner tutorial")
    print(format_github_search(search_result))
