import os
from openai import OpenAI

client = OpenAI()
print(f"Base URL: {client.base_url}")
try:
    # Tenta uma chamada simples de chat para ver se funciona
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "Oi"}]
    )
    print("Conexão com Chat bem-sucedida!")
    print(f"Resposta: {response.choices[0].message.content}")
except Exception as e:
    print(f"Erro na conexão: {e}")
