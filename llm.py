"""Adaptateur LLM multi-fournisseur : Ollama, Gemini, OpenAI, Anthropic et fallback local.
Les clés sont uniquement lues depuis l'environnement ; aucune clé n'est stockée dans le code.
"""
import json
import os
from datetime import date

def provider():
    return os.getenv("LF_LLM_PROVIDER", "ollama").strip().lower()

def available():
    p = provider()
    if p == "ollama":
        return True  # la disponibilité réelle est vérifiée lors de l'appel
    return bool({
        "gemini": os.getenv("GEMINI_API_KEY"),
        "openai": os.getenv("OPENAI_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
    }.get(p))

def _prompt(text):
    return ("Tu es le médiateur prudent de Lost & Found AI. Réponds en français, sauf si l'utilisateur "
            "utilise une autre langue. Aide à clarifier une déclaration et à organiser une vérification. "
            "Ne révèle jamais les détails privés de l'autre personne. Ne certifie jamais la propriété. "
            "N'invente aucune information. Si une donnée manque, pose une question.\n"
            f"Aujourd'hui : {date.today()}\nMessage utilisateur : {text}")

def generate_reply(text, history=None):
    p = provider()
    prompt = _prompt(text)
    if p == "ollama":
        import requests
        url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        messages = [{"role": "system", "content": "Tu es un médiateur Lost & Found prudent et respectueux de la confidentialité."}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})
        r = requests.post(url, json={"model": model, "messages": messages, "stream": False},
                          timeout=float(os.getenv("LF_LLM_TIMEOUT", "45")))
        r.raise_for_status()
        return r.json()["message"]["content"]
    if p == "gemini":
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"), contents=prompt)
        return response.text
    if p == "openai":
        from openai import OpenAI
        response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "system", "content": "Tu es un médiateur Lost & Found prudent."},
                      {"role": "user", "content": prompt}])
        return response.choices[0].message.content
    if p == "anthropic":
        import anthropic
        response = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            max_tokens=500, messages=[{"role": "user", "content": prompt}])
        return response.content[0].text
    raise RuntimeError(f"Fournisseur LLM inconnu : {p}")

def extract_slots(text):
    """Extraction facultative ; conservée en mode règles tant qu'aucun extracteur structuré n'est configuré."""
    return {}

def mediator_reply(text, history=None):
    try:
        return generate_reply(text, history), f"LLM actif : {provider()}"
    except Exception as exc:
        return fallback_reply(text), f"Fallback Python actif ({provider()} indisponible : {type(exc).__name__})"

def fallback_reply(text):
    t = (text or "").lower()
    if any(x in t for x in ("bonjour", "salut", "hello", "salam")):
        return "Bonjour ! Je suis le médiateur Lost & Found AI. Je peux vous aider à clarifier votre déclaration et les prochaines étapes."
    if any(x in t for x in ("perdu", "trouvé", "trouve", "lost", "found")):
        return "Je peux vous accompagner. Pour commencer, précisez le type d'objet, sa couleur, le lieu et la date approximative. Ne partagez pas de données sensibles."
    return "Je vous écoute. Pouvez-vous préciser votre question ? Je ne peux pas confirmer la propriété d'un objet, mais je peux guider la vérification."
