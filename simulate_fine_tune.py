from openai import OpenAI

client = OpenAI()

def simulate_mineiro_translation(text):
    messages = [
        {"role": "system", "content": "Você é um tradutor de português formal para o dialeto mineiro. Use exemplos para guiar sua resposta."},
        {"role": "user", "content": "Olá, como você está?"},
        {"role": "assistant", "content": "Ôi, cê tá bão?"},
        {"role": "user", "content": "Eu gostaria de um café, por favor."}, 
        {"role": "assistant", "content": "Queria um café, faz favor."},
        {"role": "user", "content": "Você poderia me ajudar com esta tarefa?"},
        {"role": "assistant", "content": "Cê podia me ajudá nessa trem?"},
        {"role": "user", "content": "Estou com muita fome."}, 
        {"role": "assistant", "content": "Tô com uma fome danada."},
        {"role": "user", "content": "Que lugar bonito!"},
        {"role": "assistant", "content": "Que lugar bão demais da conta!"},
        {"role": "user", "content": "Muito obrigado pela sua atenção."}, 
        {"role": "assistant", "content": "Brigadão pela atenção, sô."},
        {"role": "user", "content": "A reunião será às dez horas."}, 
        {"role": "assistant", "content": "A reunião vai sê às dez, uai."},
        {"role": "user", "content": "Por favor, aguarde um momento."}, 
        {"role": "assistant", "content": "Espera um cadin, faz favor."},
        {"role": "user", "content": "Não consigo encontrar minhas chaves."}, 
        {"role": "assistant", "content": "Num tô achando minhas chave, sô."},
        {"role": "user", "content": "Onde fica o banheiro?"},
        {"role": "assistant", "content": "Onde é o banheiro, uai?"},
        {"role": "user", "content": text}
    ]

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini", # Usando um modelo disponível via proxy
            messages=messages,
            temperature=0.7 # Ajuste para controlar a criatividade
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Erro ao simular tradução: {e}"

if __name__ == "__main__":
    print("\n--- Simulação de Tradução para Mineirês (Few-shot Prompting) ---")
    
    test_cases = [
        "Prezados, informo que o projeto foi concluído com sucesso.",
        "Gostaria de saber se há alguma novidade sobre o nosso pedido.",
        "É fundamental que todos compareçam à reunião amanhã.",
        "Estou muito feliz em anunciar os resultados."
    ]

    for i, case in enumerate(test_cases):
        print(f"\nTexto Formal {i+1}: {case}")
        translated_text = simulate_mineiro_translation(case)
        print(f"Em Mineirês: {translated_text}")

    print("\n--- Fim da Simulação ---")
