import google.generativeai as genai


def _call_gemini(api_key, prompt):
    """Call Gemini API and return the response text."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"⚠️ AI Summary unavailable: {str(e)}"


def get_feature_summary(api_key, feature_name, stats_dict):
    """Generate an AI summary for a single feature's distribution."""
    if not api_key:
        return _fallback_feature_summary(feature_name, stats_dict)

    stats_text = "\n".join([f"- {k}: {v}" for k, v in stats_dict.items()])
    prompt = (
        f"You are a data analyst assistant. Analyze the following statistics for the "
        f"feature '{feature_name}' from a dataset and provide a clear, concise, "
        f"insightful summary in 3-4 sentences. Mention the distribution shape, "
        f"central tendency, spread, and any notable patterns.\n\n"
        f"Feature: {feature_name}\n"
        f"Statistics:\n{stats_text}"
    )
    return _call_gemini(api_key, prompt)


def get_relationship_summary(api_key, feature_a, feature_b, correlation, stats):
    """Generate an AI summary for the relationship between two features."""
    if not api_key:
        return _fallback_relationship_summary(feature_a, feature_b, correlation)

    prompt = (
        f"You are a data analyst assistant. Analyze the relationship between "
        f"'{feature_a}' and '{feature_b}'. The Pearson correlation coefficient "
        f"is {correlation:.4f}.\n\n"
        f"Additional statistics:\n{stats}\n\n"
        f"Provide a clear, concise, insightful explanation in 3-4 sentences. "
        f"Describe the strength and direction of the relationship, what it means "
        f"practically, and any caveats."
    )
    return _call_gemini(api_key, prompt)


def _fallback_feature_summary(feature_name, stats_dict):
    """Basic text summary when no API key is provided."""
    mean = stats_dict.get("mean", "N/A")
    std = stats_dict.get("std", "N/A")
    min_val = stats_dict.get("min", "N/A")
    max_val = stats_dict.get("max", "N/A")
    return (
        f"📊 **{feature_name}** has a mean of {mean} with a standard deviation of {std}. "
        f"Values range from {min_val} to {max_val}. "
        f"Enter a Gemini API key in the sidebar for a detailed AI-powered analysis."
    )


def _fallback_relationship_summary(feature_a, feature_b, correlation):
    """Basic text summary when no API key is provided."""
    strength = "strong" if abs(correlation) > 0.7 else "moderate" if abs(correlation) > 0.4 else "weak"
    direction = "positive" if correlation > 0 else "negative"
    return (
        f"📊 There is a **{strength} {direction} correlation** ({correlation:.4f}) "
        f"between **{feature_a}** and **{feature_b}**. "
        f"Enter a Gemini API key in the sidebar for a detailed AI-powered analysis."
    )
