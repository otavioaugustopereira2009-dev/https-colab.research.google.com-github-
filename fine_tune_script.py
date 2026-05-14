import os
import json
from openai import OpenAI

client = OpenAI()

def validate_dataset(file_path):
    print(f"Validando arquivo: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                data = json.loads(line)
                if "prompt" not in data or "completion" not in data:
                    print(f"Erro na linha {i+1}: Faltando 'prompt' ou 'completion'")
                    return False
        print("Dataset validado com sucesso!")
        return True
    except Exception as e:
        print(f"Erro na validação: {e}")
        return False

def upload_file(file_path):
    print("Fazendo upload do arquivo para a OpenAI...")
    try:
        response = client.files.create(
            file=open(file_path, "rb"),
            purpose="fine-tune"
        )
        print(f"Upload concluído. File ID: {response.id}")
        return response.id
    except Exception as e:
        print(f"Erro no upload: {e}")
        return None

def start_fine_tuning(file_id):
    print("Iniciando job de fine-tuning...")
    try:
        # Usando gpt-4o-mini-2024-07-18 como base para fine-tuning (exemplo comum)
        # Note: No ambiente real, precisamos verificar os modelos disponíveis para fine-tuning
        response = client.fine_tuning.jobs.create(
            training_file=file_id,
            model="gpt-4o-mini-2024-07-18" 
        )
        print(f"Job criado com sucesso. Job ID: {response.id}")
        return response.id
    except Exception as e:
        print(f"Erro ao iniciar fine-tuning: {e}")
        return None

if __name__ == "__main__":
    dataset_path = "mineiro_dataset.jsonl"
    if validate_dataset(dataset_path):
        # Em um cenário real, as linhas abaixo seriam executadas.
        # Para esta demonstração, vamos apenas simular a chamada ou tentar se as credenciais permitirem.
        # file_id = upload_file(dataset_path)
        # if file_id:
        #     start_fine_tuning(file_id)
        pass
