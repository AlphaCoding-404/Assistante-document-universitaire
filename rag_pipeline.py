from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
import torch


class RAGPipeline:

    def __init__(self, retriever):
        self.retriever = retriever
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )
        print("Device :", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
        ).to(self.device)

    def ask(self, question):
        retrieved_docs = self.retriever.search(question ,top_k=2)
        context = "\n\n".join(retrieved_docs)
        #Limite de context
        context = context[:3000]
        prompt = f"""
Tu es une assistante universitaire spécialisée dans l'analyse de documents académiques.

RÈGLES :
- Réponds uniquement avec les informations du CONTEXTE.
- Si la réponse n'existe pas dans le contexte, dis-le clairement.
- Cite les sources sous forme [Source X].
- Sois pédagogique et structuré.

CONTEXTE :
{context}

QUESTION :
{question}

RÉPONSE :
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=220,
                max_length=1024,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # REMOVE PROMPT FROM OUTPUT
        generated_tokens = outputs[0][
            inputs["input_ids"].shape[1]:
        ]
        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )
        answer = response.strip()
        
        #CLEAN INCOMPLETE SENTENCE
        last_period = answer.rfind(".")
        if last_period != -1:
            answer = answer[:last_period + 1]

        return answer