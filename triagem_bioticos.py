import cv2
import numpy as np
import os
import shutil

# 1. Definição dos Diretórios
diretorio_origem = '/home/vicom04/PIBIC2/dataset/imagens_para_triagem_bioticos/'
diretorio_destino = '/home/vicom04/PIBIC2/dataset/train/'

pastas_severidade = {
    'Leve': os.path.join(diretorio_destino, 'Agentes_Bioticos_Leve'),
    'Moderado': os.path.join(diretorio_destino, 'Agentes_Bioticos_Moderado'),
    'Severo': os.path.join(diretorio_destino, 'Agentes_Bioticos_Severo')
}

# Garante que as pastas de destino existem
for pasta in pastas_severidade.values():
    os.makedirs(pasta, exist_ok=True)

# 2. Limiares Matemáticos de Severidade
# (Podem precisar de um ajuste fino diferente dos abióticos, 
# pois lesões fúngicas costumam cobrir áreas menores que a clorose)
LIMITE_LEVE = 15      # Até 15% da folha com manchas/lesões
LIMITE_MODERADO = 35  # De 15.01% a 35% da folha com lesões
                      # Acima de 35% será classificado como Severo

def calcular_porcentagem_lesao(caminho_imagem):
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        return -1

    # Converte para HSV
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

    # Máscara 1: Isola o Tecido Verde (Saudável)
    limite_inferior_verde = np.array([30, 40, 40])
    limite_superior_verde = np.array([85, 255, 255])
    mascara_verde = cv2.inRange(hsv, limite_inferior_verde, limite_superior_verde)

    # Máscara 2: Isola Lesões Fúngicas/Bacterianas (Tons de marrom, ferrugem e necrose escura)
    limite_inferior_lesao = np.array([0, 30, 20])
    limite_superior_lesao = np.array([25, 255, 200])
    mascara_lesao = cv2.inRange(hsv, limite_inferior_lesao, limite_superior_lesao)

    # Rotina algébrica
    pixels_verdes = cv2.countNonZero(mascara_verde)
    pixels_lesao = cv2.countNonZero(mascara_lesao)
    
    area_total_folha = pixels_verdes + pixels_lesao
    
    if area_total_folha == 0:
        return 0
        
    porcentagem_dano = (pixels_lesao / area_total_folha) * 100
    return porcentagem_dano

# 3. Execução da Triagem
print("Iniciando varredura de patógenos (Agentes Bióticos)...")

for nome_arquivo in os.listdir(diretorio_origem):
    caminho_completo = os.path.join(diretorio_origem, nome_arquivo)
    
    if not os.path.isfile(caminho_completo):
        continue
        
    porcentagem = calcular_porcentagem_lesao(caminho_completo)
    
    if porcentagem == -1:
        print(f"Erro de leitura: {nome_arquivo} - Arquivo ignorado.")
        continue

    # Regra de distribuição
    if porcentagem <= LIMITE_LEVE:
        classe = 'Leve'
    elif porcentagem <= LIMITE_MODERADO:
        classe = 'Moderado'
    else:
        classe = 'Severo'
        
    destino_final = os.path.join(pastas_severidade[classe], nome_arquivo)
    shutil.copy(caminho_completo, destino_final)
    
    print(f"[{classe}] {nome_arquivo} | Área lesionada: {porcentagem:.2f}%")

print("\nTriagem concluída! Imagens de fungos e bactérias separadas.")
