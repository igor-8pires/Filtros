```python
from matplotlib.image import imread                                      #Biblioteca para ler a imagem
import matplotlib.pyplot as plt                                          #Biblioteca para plotar a imagem
import numpy as np                                                       #Biblioteca para manipular matrizes

# Função que converte a imagem para tons de cinza
def rgb2gray(rgb):
    return np.dot(rgb[...,:3],                              # Multiplica os valores de cada pixel pelos valores de conversão
                  [0.2989,0.5870,0.1140])                   # Determinado pela ITU-R BT.601-7 luminance transform

# Função que aplica o filtro gaussiano
def filtro_gaussiano(s, n=np.array([3,3])):
    n=(n-1)/2
    x,y=np.meshgrid(np.arange(-n[1],n[1]+1),np.arange(-n[0],n[0]+1))    #Cria a matriz de coordenadas
    a=-(x**2+y**2)/(2*s**2)                                             #Calcula a matriz de angulo
    h=np.exp(a)                                                         #Calcula a matriz de borramento
    h[h<np.finfo(float).eps*h.max()]=0                                  #Zera os valores menores que o epsilon
    sumh=np.sum(h)                                                      #Soma os valores da matriz
    if sumh!=0:                                                         #Verifica se a soma é diferente de zero
        h=h/sumh                                                    #Divide a matriz pela soma
    return h

def blur(k,a):
    eps=2**-52                                                      #epsilon
    ln=max(1,k)                                                     #Comprimento do borramento
    half=(ln-1)/2                                                   #Metade do comprimento do borramento
    phi= np.mod(a,180)/180*np.pi                                    #Angulo de borramento

    cosphi=np.cos(phi)                                              #Cosseno do angulo de borramento
    sinphi=np.sin(phi)                                              #Seno do angulo de borramento
    xsign=np.sign(cosphi)                                           #Sinal do cosseno do angulo de borramento
    linewdt=1                                                       #Largura da linha


    sx=np.fix(half*cosphi+linewdt*xsign - ln*eps)                   #Tamanho da imagem em x
    sy=np.fix(half*sinphi+linewdt - ln*eps)                         #Tamanho da imagem em y
    X,Y=np.meshgrid(np.arange(0,sx+1,xsign),np.arange(0,sy+1))      #Cria a matriz de coordenadas

    d2l=(Y*cosphi-X*sinphi)                                         #Distancia do pixel ao centro da linha
    rad=np.sqrt(X**2+Y**2)                                          #Distancia do pixel ao centro da imagem

    lastpix=np.where((np.abs(d2l)<=linewdt)&(rad>=half))            #Ultimo pixel da linha
    x2lastpix=half - np.abs((X[lastpix]
                             + d2l[lastpix]*sinphi)/cosphi)         #Distancia do ultimo pixel da linha ao centro da imagem

    d2l[lastpix]=np.sqrt(d2l[lastpix]**2 + x2lastpix**2)            #Distancia do ultimo pixel da linha ao centro da imagem
    d2l= linewdt + eps - np.abs(d2l)                                #Distancia do pixel ao centro da linha
    d2l[d2l<0]=0                                                    #Distancia do pixel ao centro da linha

    h=np.rot90(d2l,2)                                               #Rotaciona a matriz
    H=np.zeros((((h.shape[0]*2)-1),((h.shape[1]*2)-1)))             #Cria a matriz de borramento
    H[0:h.shape[0],0:h.shape[1]]=np.rot90(d2l,2)                    #Copia a matriz rotacionada para a matriz de borramento
    H[h.shape[0]-1:,h.shape[1]-1:]=d2l                              #Copia a matriz rotacionada para a matriz de borramento
    H=H/(np.sum(H)+eps*ln*ln)                                       #Normaliza a matriz de borramento

    if cosphi>0:                                                    #Verifica o sinal do cosseno do angulo de borramento
        H=np.rot90(H)                                               #Rotaciona a matriz
    return H
```

A fórmula do filtro gaussiano é representada da seguinte forma:

$$G(x, y) = \frac{1}{2\pi\sigma^2}e^{-\frac{x^2 + y^2}{2\sigma^2}}$$

A fórmula do filtro motion blur pode ser representada da seguinte forma:


 $$PSF(x,y) = \frac{1}{L} \int_{-\frac{L}{2}}^{\frac{L}{2}} \delta(x - t \cos \theta , y - t \sin \theta) dt$$




```python
# Cria uma matriz de zeros com tamanho 1001x1001
A = np.zeros((1001, 1001))

# Define uma região retangular na matriz A com valores 1
A[490:510, 450:550] = 1

# Rotaciona a matriz A em 90 graus
A = np.rot90(A)

# Aplica a transformada de Fourier na matriz A, aumentando o tamanho da matriz para (2*tamanho de A+1)
FA = np.fft.fft2(A, s=(2*A.shape[0]+1, 2*A.shape[1]+1))

# Realiza o deslocamento do espectro da transformada de Fourier
FFA = np.fft.fftshift(FA)

# Plota as imagens
fig, ax = plt.subplots(1, 5, figsize=(15, 5))

ax[0].imshow(A, cmap='gray')
ax[0].axis('off')
ax[0].set_title('Original')

ax[1].imshow(np.abs(FA), cmap='gray')
ax[1].axis('off')
ax[1].set_title('Espectro Original')

ax[2].imshow(np.abs(FFA), cmap='gray')
ax[2].axis('off')
ax[2].set_title('Espectro Deslocado')

ax[3].imshow(np.log(1+abs(FFA)), cmap='gray')
ax[3].axis('off')
ax[3].set_title('Imagem Reconstruída')

ax[4].imshow(np.angle(FFA), cmap='gray')
ax[4].axis('off')
ax[4].set_title('Ângulo da FFT')

plt.show()
```


    
![png](readme_files/readme_3_0.png)
    



```python
# Carrega a imagem
imagem = plt.imread('./Source/cameraman.png')                                               #Carrega a imagem
#fft da imagem
fft_imagem=np.fft.fft2(rgb2gray(imagem))                                                    #Aplica a transformada de Fourier na imagem
fft_imagem=np.fft.fftshift(fft_imagem)                                                      #Realiza o deslocamento do espectro da transformada de Fourier

# Aplica o filtro gaussiano
PSF=filtro_gaussiano(10,np.array([9,9]))                                                    #Aplica o filtro gaussiano
OTF=np.fft.fft2(PSF,s=(fft_imagem.shape[0],fft_imagem.shape[1]))                            #Aplica a transformada de Fourier na matriz do filtro gaussiano
OTF=np.fft.fftshift(OTF)                                                                    #Realiza o deslocamento do espectro da transformada de Fourier
PSF=np.abs(np.fft.ifftshift(np.fft.ifft2(OTF)))                                             #Aplica a transformada inversa de Fourier na matriz do filtro gaussiano
Afilt=fft_imagem*OTF                                                                        #Aplica o filtro gaussiano na imagem
Afilt=np.fft.ifft2(Afilt)                                                                   #Aplica a transformada inversa de Fourier na imagem

# Plota a imagem
fig, img =plt.subplots(1,4, figsize=(20, 5))
img[0].imshow(rgb2gray(imagem),cmap='gray')
img[0].set_title('Imagem original')
img[0].axis('off')
img[1].imshow(np.log(1+PSF),interpolation='nearest',cmap='gray')
img[1].set_title('PSF')
img[1].axis('off')
img[2].imshow(np.log(1+np.abs(OTF)),cmap='gray')
img[2].set_title('OTF')
img[2].axis('off')
img[3].imshow(abs(Afilt),cmap='gray')
img[3].set_title('Imagem filtrada')
img[3].axis('off')
plt.show()

```


    
![png](readme_files/readme_4_0.png)
    



```python
# Aplica o filtro gaussiano na imagem
A = plt.imread('./Source/BBC_grey_testcard.png')                                           #Entra com imagem
FA = np.fft.fftshift(np.fft.fft2(rgb2gray(A)))                                      #Calcula a fft da imagem
PSF = filtro_gaussiano(6, np.array([9,9]))                                          #Cria o filtro gaussiano
OTF = np.fft.fft2(PSF, s=FA.shape)                                                  #Calcula a fft do filtro
OTF = np.fft.fftshift(OTF)                                                          #Calcula o shift da fft do filtro
PSF = np.abs(np.fft.ifftshift(np.fft.ifft2(OTF)))                                   #Recriar o filtro do tamanho d imagem(para plotar)
Afilt = FA * OTF                                                                    #Multiplica a imagem pelo filtro
Afilt = np.fft.ifft2(np.fft.ifftshift(Afilt))                                       #Calcula a ifft da imagem com o filtro

# Plota as imagens
fig, img = plt.subplots(1, 4, figsize=(20, 5), sharex=True, sharey=True)
img[0].imshow(rgb2gray(A), cmap='gray')
img[0].set_title('Imagem original')
img[0].axis('off')
img[1].imshow(np.log(1 + PSF), cmap='gray')
img[1].set_title('PSF')
img[1].axis('off')
img[2].imshow(np.log(1 + np.abs(OTF)), cmap='gray')
img[2].set_title('OTF')
img[2].axis('off')
img[3].imshow(abs(Afilt), cmap='gray')
img[3].set_title('Imagem filtrada')
img[3].axis('off')
plt.show()

# Aplica o filtro gaussiano na imagem com ruído na fase
PSF=filtro_gaussiano(6)                                                         #Cria o filtro gaussiano
OTF=np.fft.fft2(PSF,s=FA.shape)                                                 #Calcula a fft do filtro
X,Y=OTF.shape                                                                   #Pega o tamanho da imagem
rlow=int((X/2)-3)                                                               #Calcula o limite inferior da região
rhigh=int((X/2)+3)                                                              #Calcula o limite superior da região
clow=int((Y/2)-3)                                                               #Calcula o limite esquerdo da região
chigh=int((Y/2)+3)                                                              #Calcula o limite direito da região
Fphase=np.angle(OTF)                                                            #Calcula a fase da fft do filtro
Fphase[rlow:rhigh , clow:chigh]= (Fphase[rlow:rhigh,clow:chigh]                 #Adiciona ruído na fase
                                  + 0.7*np.pi*np.random.randn()  )
OTF=np.abs(OTF)*np.exp(np.sqrt(-1+0j)*Fphase)                                   #Calcula a fft do filtro
OTF=np.fft.fftshift(OTF)                                                        #Calcula o shift da fft do filtro
Afilt=FA*OTF                                                                    #Multiplica a imagem pelo filtro
Afilt=np.fft.ifft2(np.fft.ifftshift(Afilt))                                     #Calcula a ifft da imagem com o filtro
psfnew=np.fft.ifft2(np.fft.ifftshift(OTF))                                      #Calcula a ifft do filtro

# Plota as imagens
fig, img =plt.subplots(1,4, figsize=(20, 5), sharex=True, sharey=True)
img[0].imshow(rgb2gray(A),cmap='gray')
img[0].set_title('Imagem original')
img[0].axis('off')
img[1].imshow(abs(np.fft.fftshift((psfnew))),cmap='gray')
img[1].set_title('PSF')
img[1].axis('off')
img[2].imshow((1+np.abs(OTF)),cmap='gray')
img[2].set_title('OTF')
img[2].axis('off')
img[3].imshow(abs(Afilt),cmap='gray')
img[3].set_title('Imagem filtrada')
img[3].axis('off')
plt.show()

# Aplica o filtro de borramento na imagem
PSF=blur(30,30)                                                         #Cria o filtro de borramento
OTF=np.fft.fft2(PSF,s=FA.shape)                                         #Calcula a fft do filtro
OTF=np.fft.fftshift(OTF)                                                #Calcula o shift da fft do filtro
Afilt=FA*OTF                                                            #Multiplica a imagem pelo filtro
Afilt=np.fft.ifft2(np.fft.ifftshift(Afilt))                             #Calcula a ifft da imagem com o filtro

# Plota as imagens
fig, img =plt.subplots(1,4, figsize=(20, 5))
img[0].imshow(rgb2gray(A),cmap='gray')
img[0].set_title('Imagem original')
img[0].axis('off')
img[1].imshow(np.log(1+np.flipud(np.rot90(PSF))),cmap='gray')
img[1].set_title('PSF')
img[1].axis('off')
img[2].imshow(np.log(1 + abs(OTF)), cmap='gray')
img[2].set_title('OTF')
img[2].axis('off')
img[3].imshow(abs(Afilt),cmap='gray')
img[3].set_title('Imagem filtrada')
img[3].axis('off')
plt.show()

```


    
![png](readme_files/readme_5_0.png)
    



    
![png](readme_files/readme_5_1.png)
    



    
![png](readme_files/readme_5_2.png)
    



```python
# Função que aplica o filtro gaussiano
def filtro_gaussiano(imagem, s, n=3):

    # Cria a matriz do filtro gaussiano
    matriz = np.zeros(imagem.shape)                                                #Cria uma matriz de zeros com o tamanho da imagem

    # Preenche a matriz com os valores do filtro gaussiano
    for i in range(n):
        for j in range(n):
            x = i - (n//2)                                                          #Calcula a posição do pixel
            y = j - (n//2)                                                          #Calcula a posição do pixel
            matriz[i,j] = np.exp(-(x**2 + y**2)/(2*s**2))                           #Calcula o valor do filtro gaussiano

    # Normaliza a matriz
    matriz = matriz/np.sum(matriz)                                                  #Normaliza a matriz
    matriz=np.fft.fft2(matriz)                                                      #Calcula a fft da matriz
    matriz=np.fft.fftshift(matriz)                                                  #Calcula o shift da fft da matriz
    # Aplica o filtro na imagem
    imagem = imagem*matriz                                                          #Aplica o filtro na imagem

    return imagem

#fft da imagem
imagem=(plt.imread('./Source/Car_moire.png'))                      #Carrega a imagem
fft_imagem=np.fft.fft2(rgb2gray(imagem))                                                #Calcula a fft da imagem
fft_imagem=np.fft.fftshift(fft_imagem)                                                  #Calcula o shift da fft da imagem
# Aplica o filtro gaussiano
imagem_filtrada = filtro_gaussiano(fft_imagem,12,20)                                    #Aplica o filtro gaussiano

# Aplica a transformada inversa
ifft_imagem=np.abs(np.fft.ifft2(imagem_filtrada))                                       #Calcula a ifft da imagem filtrada

# Plota a imagem
fig, img =plt.subplots(1,2)
img[0].imshow(rgb2gray(imagem),cmap='gray')
img[0].set_title('Imagem original')
img[0].axis('off')
img[1].imshow(ifft_imagem,cmap='gray')
img[1].set_title('Imagem filtrada')
img[1].axis('off')
plt.show()
```


    
![png](readme_files/readme_6_0.png)
    

