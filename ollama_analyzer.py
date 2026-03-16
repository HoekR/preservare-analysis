import ollama
from typing import Optional



class OllamaAnalyzer:
    def __init__(self, model: str = "llava", host: str = None):
        """
        Initializes the analyzer with a specific Ollama model.
        
        Args:
            model (str): The name of the model to use (e.g., 'llava', 'nuextract-custom').
            host (str, optional): The host address for the Ollama server. Defaults to None.
        """
        self.model = model
        # The correct class is `Client`. We instantiate it here.
        self.client = ollama.Client(host=host)

    def analyze_image(self, base64_image: str, prompt: str) -> str:
        """
        Sends the image and prompt to the Ollama model for analysis.
        """
        if not base64_image:
            return "Error: Invalid image data."
            
        try:
            # Use the instantiated client to make the call
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'user',
                        'content': prompt,
                        'images': [base64_image]
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"An error occurred while communicating with Ollama: {e}"

    def analyze_text(self, text: str, prompt: Optional[str] = None) -> str:
        """
        Analyzes the given text using the Ollama model.

        Args:
            text (str): The text to analyze.
            prompt (str, optional): An optional prompt to guide the analysis.

        Returns:
            str: The analysis result from the Ollama model.
        """
        if not text:
            return "Error: No text provided."

        user_content = prompt if prompt else "Analyze the following text:"
        user_content += f"\n{text}"

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'user',
                        'content': user_content
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"An error occurred while communicating with Ollama: {e}"