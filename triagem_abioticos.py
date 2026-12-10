import cv2
import numpy as np
import os
import shutil

# 1. Definição dos Diretórios
diretorio_origem = '/home/vicom04/PIBIC2/dataset/imagens_para_triagem/'
diretorio_destino = '/home/vicom04/PIBIC2/dataset/train/'

pastas_severidade = {
    'Leve': os.path.join(diretorio_destino, 'Agentes_Abioticos_Leve'),
    'Moderado': os.path.join(diretorio_destino, 'Agentes_Abioticos_Moderado'),
    'Severo': os.path.join(diretorio_destino, 'Agentes_Abioticos_Severo')
}

# Garante que as pastas de destino existem
for pasta in pastas_severidade.values():
    os.makedirs(pasta, exist_ok=True)

# 2. Limiares Matemáticos de Severidade
# (Ajuste esses valores após validar com o Prof. Júlio César Ferreira)
LIMITE_LEVE = 30      # Até 30% da folha amarelada
LIMITE_MODERADO = 60  # De 30.01% a 60% da folha amarelada
                      # Acima de 60% será classificado como Severo

def calcular_porcentagem_amarelo(caminho_imagem):
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        return -1

    # Converte de BGR (padrão OpenCV) para HSV (facilita separação de tonalidades)
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

    # Máscara 1: Isola o Tecido Verde (Saudável)
    limite_inferior_verde = np.array([35, 40, 40])
    limite_superior_verde = np.array([85, 255, 255])
    mascara_verde = cv2.inRange(hsv, limite_inferior_verde, limite_superior_verde)

    # Máscara 2: Isola o Tecido Amarelado/Clorótico (Agentes Abióticos)
    # Rastreia desde a transição do verde-limão até o amarelo intenso
    limite_inferior_amarelo = np.array([15, 40, 40])
    limite_superior_amarelo = np.array([34, 255, 255])
    mascara_amarelo = cv2.inRange(hsv, limite_inferior_amarelo, limite_superior_amarelo)

    # Rotina algébrica: Contagem dos pixels
    pixels_verdes = cv2.countNonZero(mascara_verde)
    pixels_amarelos = cv2.countNonZero(mascara_amarelo)
    
    area_total_folha = pixels_verdes + pixels_amarelos
    
    # Prevenção de erro caso o fundo escuro apague toda a folha
    if area_total_folha == 0:
        return 0
        
    # Calcula a porcentagem matemática exata do dano
    porcentagem_dano = (pixels_amarelos / area_total_folha) * 100
    return porcentagem_dano

# 3. Execução da Triagem
print("Iniciando o processamento digital das imagens...")

for nome_arquivo in os.listdir(diretorio_origem):
    caminho_completo = os.path.join(diretorio_origem, nome_arquivo)
    
    # Pula diretórios, processa apenas arquivos de imagem
    if not os.path.isfile(caminho_completo):
        continue
        
    porcentagem = calcular_porcentagem_amarelo(caminho_completo)
    
    if porcentagem == -1:
        print(f"Erro de leitura: {nome_arquivo} - Arquivo ignorado.")
        continue

    # Regra de distribuição para as 3 classes
    if porcentagem <= LIMITE_LEVE:
        classe = 'Leve'
    elif porcentagem <= LIMITE_MODERADO:
        classe = 'Moderado'
    else:
        classe = 'Severo'
        
    # Copia a imagem para a subpasta End-to-End correspondente no dataset
    destino_final = os.path.join(pastas_severidade[classe], nome_arquivo)
    shutil.copy(caminho_completo, destino_final)
    
    print(f"[{classe}] {nome_arquivo} | Dano calculado: {porcentagem:.2f}%")

print("\nTriagem automática concluída com sucesso! Imagens separadas no diretório train.")
