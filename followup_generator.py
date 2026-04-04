"""
Generate structured follow-up question tree using Gemini.
"""

import google.generativeai as genai
import json
import yaml

class FollowupGenerator:
    def __init__(self, config):
        genai.configure(api_key=config['gemini']['api_key'])
        self.model = genai.GenerativeModel(config['gemini']['model'])
        self.max_questions = config['followup']['max_questions']

    def generate(self, query: str, context: str) -> dict:
        prompt = f"""
You are a veterinary diagnostic assistant. Based on the user's query and the retrieved textbook excerpts, generate a list of follow-up questions needed to make a confident diagnosis.

User query: {query}

Retrieved context:
{context}

Return a JSON array of questions. Each question must have:
- "id": string (unique)
- "type": one of ["mcq", "range", "boolean", "text"]
- "text": the question text
- "options": list of strings (for mcq)
- "min": number (for range)
- "max": number (for range)

Limit to {self.max_questions} questions. Focus on differentiating key symptoms, species, lab values, or history.
Output only valid JSON, no extra text.
"""
        response = self.model.generate_content(prompt)
        # Extract JSON from response
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        try:
            questions = json.loads(text)
        except:
            # Fallback: empty list
            questions = []
        return {"questions": questions}