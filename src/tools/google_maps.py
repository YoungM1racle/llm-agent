"""
Google Maps Tool - Uses Serper API for Places search (same API as Google Search)
"""

import requests
from typing import Optional


class GoogleMapsTool:
    """Google Maps tool using Serper API for places search."""
    
    def __init__(self, serper_api_key: str):
        """
        Initialize the Google Maps tool.
        
        Args:
            serper_api_key: Serper API key (same as used for Google Search)
        """
        self.api_key = serper_api_key
        self.base_url = "https://google.serper.dev"
    
    def search_places(self, query: str, location: Optional[str] = None, num_results: int = 5) -> dict:
        """
        Search for places using Google Maps via Serper API.
        
        Args:
            query: Search query (e.g., "restaurants", "tourist attractions")
            location: Location to search in (e.g., "Tokyo, Japan")
            num_results: Number of results to return
        
        Returns:
            Dictionary with places information
        """
        try:
            url = f"{self.base_url}/places"
            headers = {
                "X-API-KEY": self.api_key,
                "Content-Type": "application/json"
            }
            
            # Combine query with location if provided
            search_query = f"{query} in {location}" if location else query
            
            payload = {
                "q": search_query,
                "num": num_results
            }
            
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for place in data.get("places", [])[:num_results]:
                results.append({
                    "name": place.get("title", "Unknown"),
                    "address": place.get("address", "Address not available"),
                    "rating": place.get("rating", "N/A"),
                    "reviews": place.get("reviews", 0),
                    "type": place.get("type", ""),
                    "phone": place.get("phone", ""),
                    "website": place.get("website", ""),
                    "hours": place.get("hours", ""),
                    "description": place.get("description", "")
                })
            
            return {
                "query": search_query,
                "location": location,
                "results": results
            }
            
        except Exception as e:
            return {"error": f"Google Maps search failed: {str(e)}"}
    
    def get_directions_info(self, origin: str, destination: str) -> dict:
        """
        Get general directions/route information between two places.
        Uses Google Search to find route information.
        
        Args:
            origin: Starting location
            destination: Destination location
        
        Returns:
            Dictionary with route information
        """
        try:
            url = f"{self.base_url}/search"
            headers = {
                "X-API-KEY": self.api_key,
                "Content-Type": "application/json"
            }
            
            payload = {
                "q": f"directions from {origin} to {destination} travel time",
                "num": 3
            }
            
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            # Extract relevant information
            result = {
                "origin": origin,
                "destination": destination,
                "search_results": []
            }
            
            # Check for answer box first
            if "answerBox" in data:
                result["quick_answer"] = data["answerBox"].get("answer", data["answerBox"].get("snippet", ""))
            
            # Get organic results
            for item in data.get("organic", [])[:3]:
                result["search_results"].append({
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", "")
                })
            
            return result
            
        except Exception as e:
            return {"error": f"Directions search failed: {str(e)}"}
    
    def search_nearby(self, place_type: str, location: str, num_results: int = 5) -> dict:
        """
        Search for nearby places of a specific type.
        
        Args:
            place_type: Type of place (e.g., "restaurant", "hotel", "supermarket")
            location: Location to search near
            num_results: Number of results
        
        Returns:
            Dictionary with nearby places
        """
        return self.search_places(f"{place_type} near", location, num_results)


def format_places_response(places_data: dict) -> str:
    """Format places search results into a readable string."""
    if "error" in places_data:
        return f"Google Maps Error: {places_data['error']}"
    
    output = f"Places search: {places_data.get('query', '')}\n\n"
    
    for i, place in enumerate(places_data.get("results", []), 1):
        output += f"{i}. {place['name']}\n"
        output += f"   Address: {place['address']}\n"
        if place.get('rating') and place['rating'] != "N/A":
            output += f"   Rating: {place['rating']} ({place.get('reviews', 0)} reviews)\n"
        if place.get('type'):
            output += f"   Type: {place['type']}\n"
        if place.get('hours'):
            output += f"   Hours: {place['hours']}\n"
        output += "\n"
    
    return output


def format_directions_response(directions_data: dict) -> str:
    """Format directions response into a readable string."""
    if "error" in directions_data:
        return f"Google Maps Error: {directions_data['error']}"
    
    output = f"Directions from {directions_data.get('origin', '')} to {directions_data.get('destination', '')}:\n\n"
    
    if "quick_answer" in directions_data:
        output += f"Quick Info: {directions_data['quick_answer']}\n\n"
    
    output += "Related Information:\n"
    for result in directions_data.get("search_results", []):
        output += f"- {result['title']}\n"
        output += f"  {result['snippet']}\n\n"
    
    return output


if __name__ == "__main__":
    # Test requires API key
    import os
    api_key = os.environ.get("SERPER_API_KEY", "your-api-key-here")
    
    maps = GoogleMapsTool(api_key)
    
    # Test places search
    result = maps.search_places("tourist attractions", "Tokyo, Japan")
    print(format_places_response(result))
