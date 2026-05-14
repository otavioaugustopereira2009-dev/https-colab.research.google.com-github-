from openai import OpenAI
client = OpenAI()

try:
    models = client.models.list()
    print("Modelos disponíveis:")
    for model in models.data:
        if "gpt" in model.id:
            print(f"- {model.id}")
except Exception as e:
    print(f"Erro ao listar modelos: {e}")
