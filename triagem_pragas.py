import cv2
import numpy as np
import os
import shutil

# 1. Definição dos Diretórios
diretorio_origem = '/home/vicom04/PIBIC2/dataset/imagens_para_triagem_pragas/'
diretorio_destino = '/home/vicom04/PIBIC2/dataset/train/'

pastas_severidade = {
    'Leve': os.path.join(diretorio_destino, 'Pragas_Leve'),
    'Moderado': os.path.join(diretorio_destino, 'Pragas_Moderado'),
    'Severo': os.path.join(diretorio_destino, 'Pragas_Severo')
}

# Garante que as pastas de destino existem
for pasta in pastas_severidade.values():
    os.makedirs(pasta, exist_ok=True)

# 2. Limiares Matemáticos de Severidade
# (Ajustáveis conforme validação agronômica dos buracos consumidos)
LIMITE_LEVE = 10      # Até 10% da área foliar consumida/perfurada
LIMITE_MODERADO = 30  # De 10.01% a 30% da área consumida
                      # Acima de 30% consumido será classificado como Severo

def calcular_area_consumida(caminho_imagem):
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        return -1

    # Converte para tons de cinza para análise de bordas e formato
    gray = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    
    # Suaviza a imagem para reduzir o ruído
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Binarização (Limiarização) para separar a folha do fundo
    # Funciona melhor se o fundo for padronizado/sólido
    _, thresh = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Encontra os contornos da folha
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contornos:
        return 0

    # Pega o maior contorno (a folha principal)
    maior_contorno = max(contornos, key=cv2.contourArea)
    
    # Área de pixels do tecido real que restou (tecido verde intacto)
    area_real = cv2.contourArea(maior_contorno)
    
    # Cria uma casca convexa (Convex Hull) ao redor da folha
    # O Convex Hull liga os pontos extremos da borda como se fosse um "elástico"
    # Assim, ele estima o formato geométrico original da folha (antes dela ser comida)
    casca = cv2.convexHull(maior_contorno)
    area_original_estimada = cv2.contourArea(casca)

    if area_original_estimada == 0:
        return 0

    # Calcula o tamanho das perfurações e partes comidas
    area_comida = area_original_estimada - area_real
    
    # Converte para porcentagem
    porcentagem_dano = (area_comida / area_original_estimada) * 100
    
    # Prevenção caso a estimativa dê valores muito baixos
    if porcentagem_dano < 0:
        porcentagem_dano = 0
        
    return porcentagem_dano

# 3. Execução da Triagem
print("Iniciando análise geométrica de Danos Mecânicos (Pragas)...")

for nome_arquivo in os.listdir(diretorio_origem):
    caminho_completo = os.path.join(diretorio_origem, nome_arquivo)
    
    if not os.path.isfile(caminho_completo):
        continue
        
    porcentagem = calcular_area_consumida(caminho_completo)
    
    if porcentagem == -1:
        print(f"Erro de leitura: {nome_arquivo} - Arquivo ignorado.")
        continue

    # Regra de distribuição End-to-End
    if porcentagem <= LIMITE_LEVE:
        classe = 'Leve'
    elif porcentagem <= LIMITE_MODERADO:
        classe = 'Moderado'
    else:
        classe = 'Severo'
        
    destino_final = os.path.join(pastas_severidade[classe], nome_arquivo)
    shutil.copy(caminho_completo, destino_final)
    
    print(f"[{classe}] {nome_arquivo} | Tecido consumido: {porcentagem:.2f}%")

print("\nTriagem concluída! Imagens de perfurações separadas por severidade.")
