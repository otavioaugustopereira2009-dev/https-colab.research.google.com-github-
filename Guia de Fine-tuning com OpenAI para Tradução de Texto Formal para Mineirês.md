# Guia de Fine-tuning com OpenAI para Tradução de Texto Formal para Mineirês

Este guia detalha o processo de fine-tuning de um modelo de linguagem da OpenAI para traduzir textos do português formal para o dialeto mineiro. O fine-tuning permite adaptar um modelo pré-treinado a uma tarefa específica, melhorando seu desempenho e alinhamento com o estilo desejado.

## 1. Preparação do Dataset

O primeiro passo é criar um dataset de treinamento no formato JSONL (JSON Lines). Cada linha do arquivo deve ser um objeto JSON contendo um par de `prompt` e `completion`. O `prompt` é a entrada que o modelo receberá (texto formal) e a `completion` é a saída esperada (texto em mineirês).

**Formato do arquivo JSONL:**

```json
{"prompt": "<texto formal>", "completion": "<texto em mineirês>"}
{"prompt": "<texto formal>", "completion": "<texto em mineirês>"}
...
```

**Exemplo de `mineiro_dataset.jsonl`:**

```json
{"prompt": "Olá, como você está?", "completion": "Ôi, cê tá bão?"}
{"prompt": "Eu gostaria de um café, por favor.", "completion": "Queria um café, faz favor."}
{"prompt": "Você poderia me ajudar com esta tarefa?", "completion": "Cê podia me ajudá nessa trem?"}
{"prompt": "Estou com muita fome.", "completion": "Tô com uma fome danada."}
{"prompt": "Que lugar bonito!", "completion": "Que lugar bão demais da conta!"}
{"prompt": "Muito obrigado pela sua atenção.", "completion": "Brigadão pela atenção, sô."}
{"prompt": "A reunião será às dez horas.", "completion": "A reunião vai sê às dez, uai."}
{"prompt": "Por favor, aguarde um momento.", "completion": "Espera um cadin, faz favor."}
{"prompt": "Não consigo encontrar minhas chaves.", "completion": "Num tô achando minhas chave, sô."}
{"prompt": "Onde fica o banheiro?", "completion": "Onde é o banheiro, uai?"}
```

**Observações:**
*   **Qualidade dos Dados:** A qualidade e a quantidade dos exemplos são cruciais para o sucesso do fine-tuning. Quanto mais exemplos de alta qualidade, melhor o modelo aprenderá o padrão desejado.
*   **Consistência:** Mantenha a consistência no estilo e no formato das `completions`.

## 2. Validação do Dataset

Antes de enviar o dataset para a OpenAI, é importante validá-lo para garantir que está no formato correto e que não há erros. O script Python a seguir pode ser usado para essa validação.

**`fine_tune_script.py` (trecho de validação):**

```python
import json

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

if __name__ == "__main__":
    dataset_path = "mineiro_dataset.jsonl"
    if validate_dataset(dataset_path):
        print("Dataset pronto para upload.")
```

## 3. Upload do Dataset para a OpenAI

Após a validação, o dataset precisa ser enviado para os servidores da OpenAI. Isso é feito usando a API da OpenAI, que retornará um `file_id` para o arquivo.

**`fine_tune_script.py` (trecho de upload):**

```python
from openai import OpenAI

client = OpenAI()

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
```

## 4. Início do Job de Fine-tuning

Com o `file_id` do dataset, você pode iniciar o processo de fine-tuning. É necessário especificar o `training_file` (o `file_id` obtido no passo anterior) e o `model` base a ser ajustado. Recomenda-se usar modelos como `gpt-3.5-turbo` ou `gpt-4o-mini` para fine-tuning, dependendo da disponibilidade e do custo.

**`fine_tune_script.py` (trecho de início do job):**

```python
from openai import OpenAI

client = OpenAI()

def start_fine_tuning(file_id):
    print("Iniciando job de fine-tuning...")
    try:
        response = client.fine_tuning.jobs.create(
            training_file=file_id,
            model="gpt-4o-mini-2024-07-18" # Exemplo, verifique os modelos disponíveis
        )
        print(f"Job criado com sucesso. Job ID: {response.id}")
        return response.id
    except Exception as e:
        print(f"Erro ao iniciar fine-tuning: {e}")
        return None
```

## 5. Monitoramento do Progresso

Após iniciar o job, você pode monitorar seu status usando o `job_id` retornado. A OpenAI enviará eventos de progresso, e o processo pode levar algum tempo, dependendo do tamanho do dataset e da carga dos servidores.

**Exemplo de monitoramento (via API ou CLI):**

```python
# Via API
job_status = client.fine_tuning.jobs.retrieve(job_id)
print(f"Status do Job: {job_status.status}")

# Via CLI (após instalar a ferramenta OpenAI CLI)
# openai api fine_tuning.jobs follow <job_id>
```

## 6. Utilização do Modelo Fine-tuned

Uma vez que o job de fine-tuning é concluído, a OpenAI fornecerá um novo `model_id` para o seu modelo ajustado. Você pode então usar este `model_id` em suas chamadas de API para gerar `completions` com o comportamento aprendido.

**Exemplo de uso:**

```python
from openai import OpenAI

client = OpenAI()

fine_tuned_model_id = "ft:gpt-4o-mini-2024-07-18:org_id::fine_tune_id" # Substitua pelo seu model_id

response = client.chat.completions.create(
    model=fine_tuned_model_id,
    messages=[
        {"role": "system", "content": "Você é um tradutor de português formal para mineirês."},
        {"role": "user", "content": "Eu preciso de ajuda para encontrar um endereço."}
    ]
)

print(response.choices[0].message.content) # Saída esperada: "Preciso de ajuda pra achá um endereço, uai."
```

## Limitações e Considerações

*   **Custo:** O fine-tuning e o uso de modelos ajustados têm custos associados, que variam conforme o modelo base e a quantidade de dados.
*   **Acesso à API:** Certifique-se de ter uma chave de API válida da OpenAI e acesso às funcionalidades de fine-tuning.
*   **Proxy Manus:** No ambiente atual, a API da OpenAI está configurada para usar um proxy (`https://api.manus.im/api/llm-proxy/v1/`). Este proxy pode não suportar todas as funcionalidades da API original da OpenAI, como o fine-tuning direto ou a listagem de modelos para fine-tuning. Para realizar o fine-tuning, seria necessário configurar o cliente OpenAI para usar o endpoint oficial da OpenAI (`https://api.openai.com/v1/`) e ter uma chave de API com permissões adequadas.

Este guia fornece os passos essenciais para o fine-tuning. Para um projeto real, é fundamental consultar a documentação oficial da OpenAI para as informações mais atualizadas sobre modelos, custos e melhores práticas.
