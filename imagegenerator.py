from PIL import Image, ImageDraw, ImageFont
import random

def generar_imagen(numeros=5, ancho=200, alto=80):
    # Crear lienzo en blanco
    img = Image.new("L", (ancho, alto), color=255)  # L = escala de grises
    
    draw = ImageDraw.Draw(img)
    
    # Fuente (puedes usar una del sistema o descargar una TTF)
    font = ImageFont.load_default()
    
    for _ in range(numeros):
        numero = str(random.randint(0, 9))
        x = random.randint(0, ancho-20)
        y = random.randint(0, alto-20)
        draw.text((x, y), numero, font=font, fill=0)  # texto negro
    
    return img

# Ejemplo
img = generar_imagen()
img.show()
