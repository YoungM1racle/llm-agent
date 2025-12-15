"""
Weather Tool - Uses wttr.in API (free, no API key needed)
"""

import requests
from typing import Optional


def get_weather(location: str, days: int = 3) -> dict:
    """
    Get weather forecast for a location.
    
    Args:
        location: City name (e.g., "Tokyo", "Hong Kong")
        days: Number of forecast days (1-3)
    
    Returns:
        Dictionary with weather information
    """
    try:
        # wttr.in API - free, no key needed
        url = f"https://wttr.in/{location}?format=j1"
        response = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        data = response.json()
        
        # Extract current conditions
        current = data.get("current_condition", [{}])[0]
        
        result = {
            "location": location,
            "current": {
                "temperature_c": current.get("temp_C", "N/A"),
                "feels_like_c": current.get("FeelsLikeC", "N/A"),
                "humidity": current.get("humidity", "N/A"),
                "weather_desc": current.get("weatherDesc", [{}])[0].get("value", "N/A"),
                "wind_speed_kmh": current.get("windspeedKmph", "N/A"),
            },
            "forecast": []
        }
        
        # Extract forecast for requested days
        weather_data = data.get("weather", [])
        for i, day in enumerate(weather_data[:days]):
            hourly = day.get("hourly", [{}])
            # Get midday weather description (index 4 = 12:00)
            midday_desc = "N/A"
            if len(hourly) > 4:
                midday_desc = hourly[4].get("weatherDesc", [{}])[0].get("value", "N/A")
            
            forecast = {
                "date": day.get("date", "N/A"),
                "max_temp_c": day.get("maxtempC", "N/A"),
                "min_temp_c": day.get("mintempC", "N/A"),
                "description": midday_desc,
                "chance_of_rain": hourly[4].get("chanceofrain", "N/A") if len(hourly) > 4 else "N/A"
            }
            result["forecast"].append(forecast)
        
        return result
        
    except requests.exceptions.RequestException as e:
        return {"error": f"Failed to fetch weather: {str(e)}"}
    except Exception as e:
        return {"error": f"Error processing weather data: {str(e)}"}


def format_weather_response(weather_data: dict) -> str:
    """Format weather data into a readable string."""
    if "error" in weather_data:
        return f"Weather Error: {weather_data['error']}"
    
    output = f"Weather for {weather_data['location']}:\n\n"
    
    # Current conditions
    current = weather_data.get("current", {})
    output += f"Current Conditions:\n"
    output += f"  Temperature: {current.get('temperature_c', 'N/A')}°C (feels like {current.get('feels_like_c', 'N/A')}°C)\n"
    output += f"  Conditions: {current.get('weather_desc', 'N/A')}\n"
    output += f"  Humidity: {current.get('humidity', 'N/A')}%\n"
    output += f"  Wind: {current.get('wind_speed_kmh', 'N/A')} km/h\n\n"
    
    # Forecast
    output += "Forecast:\n"
    for day in weather_data.get("forecast", []):
        output += f"  {day.get('date', 'N/A')}: {day.get('description', 'N/A')}, "
        output += f"{day.get('min_temp_c', 'N/A')}°C - {day.get('max_temp_c', 'N/A')}°C, "
        output += f"Rain: {day.get('chance_of_rain', 'N/A')}%\n"
    
    return output


if __name__ == "__main__":
    # Test the weather tool
    result = get_weather("Tokyo")
    print(format_weather_response(result))
