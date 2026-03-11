import base64
import re
from groq import Groq
import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)


def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def clean_response(text):

    text = text.replace("*", "")
    text = text.replace("#", "")
    text = text.replace("\n", " ")
    text = text.replace("\u202f", " ")

    text = re.sub(r"\s+", " ", text).strip()

    return text


def format_llm_output(text):

    sections = {
        "disease": "",
        "cause": "",
        "severity": "",
        "treatment": "",
        "prevention": ""
    }

    patterns = {
        "disease": r"Detected disease or issue(.*?)(Cause of the disease)",
        "cause": r"Cause of the disease(.*?)(Severity assessment)",
        "severity": r"Severity assessment(.*?)(Practical treatment steps)",
        "treatment": r"Practical treatment steps(.*?)(Preventive measures)",
        "prevention": r"Preventive measures(.*)"
    }

    for key, p in patterns.items():

        m = re.search(p, text, re.IGNORECASE | re.DOTALL)

        if m:

            content = m.group(1).strip()

            if content.startswith(":"):
                content = content[1:].strip()

            sections[key] = content

    problems_html = f"""
    <h5>Disease</h5>
    <p>{sections['disease']}</p>

    <h5>Cause</h5>
    <p>{sections['cause']}</p>

    <h5>Severity</h5>
    <p>{sections['severity']}</p>
    """

    solutions_html = f"""
    <h5>Treatment</h5>
    <p>{sections['treatment']}</p>

    <h5>Prevention</h5>
    <p>{sections['prevention']}</p>
    """

    return problems_html, solutions_html


def plant_disease_llama_inference(image_path):

    base64_image = encode_image(image_path)

    prompt = """
You are an expert plant pathologist.

Analyze the plant leaf image and provide:

Detected disease or issue
Cause of the disease
Severity assessment
Practical treatment steps farmers can use
Preventive measures
"""

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        temperature=0.2,
        max_tokens=500
    )

    raw_output = response.choices[0].message.content

    cleaned = clean_response(raw_output)

    problems, solutions = format_llm_output(cleaned)

    return problems, solutions