# DIFICULTADES ENCONTRADAS:
# 1. 
# Instalar tensorflow en mi portatil con wsl. Dios que barbaridad, he tenido que actializar todos los paquetes de Python
# manualmente y conectarlo a WSL: Ubuntu, reinstalando todas las extensiones y metiendo mil comandos en la terminak de wsl.
# Para hacer esto he tenido que usar la IA porque no me aclaro con la instalacion de paquetes y tal porque hay mil maneras
# y sino es imposible.


# PARA TRABAJAR AQUÍ SIEMPRE TENGO QUE TENER EL BOTÓN DE ABAJO A LA IZQUIERDA CONECTADO A WSL: Ubuntu, sino no podré ejecutar nada.


# EJECUTAR ESTO SI QUIERO EJECUTAR SCRIPTS MANUALMENTE DESDE UNA TERMINAL WSL NUEVA
# source ~/tensorflow/bin/activate
# (No es necesario que esté ubicado en ningún directorio para ejecutar eso)
# ah bueno y el tensorflow debe de ser el interprete de mi entorno virtual: comprobar que siempre está en la esquina inferior derecha

import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
import logging
logging.disable(logging.WARNING)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from keras.datasets import cifar10
from keras.layers import Input, Flatten, Rescaling, Dense, Activation, Conv2D, MaxPooling2D, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from keras.layers import GlobalAveragePooling2D

# para importar las imagenes de Keras y ver en qué consisten
import keras
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
print(x_train.shape, x_train.dtype)
print(y_train.shape, y_train.dtype)
print(x_test.shape, x_test.dtype)
print(y_test.shape, y_test.dtype)

# EXPLICACIÓN DE x_train y y_train
# x_train = es un array de 50.000 imagenes de 32x32 pixeles. Cada pixel es una caracteristica de una observacion (no se muy bien que significa eso ultimo)
# y_train = es otro array de 50.000 numeros que estan asociados a cada categoria (0: avion, 1: coche, 2: pajaro, etc) y querremos que MLP nos devuelva estos valores cuando este bien entrenado.
# x_text y y_text es lo mismo pero contienen 10.000 observaciones cada uno.
# (CREO QUE LAS OBSERVACIONES SON CADA IMAGEN)


#show_image: Esta es la funcion que sale en el doc, que explica que con imshow de plt se pueden mostrar imagenes
def show_image(imagen, titulo):
    plt.figure()
    plt.suptitle(titulo)
    plt.imshow(imagen, cmap= "Greys")
    plt.show()

from random import sample # supongo que hay que cambiar esta parte en vez de random será dog

# for i in sample(list(range(len(x_train))), 3):
#     titulo = "Mostrando imagen x_train[" + str(i) + "]"
#     titulo = titulo + "-- y_train[" + str(i) + "] = " + str (y_train[i])
#     show_image(x_train[i], titulo)

from random import sample # supongo que hay que cambiar esta parte en vez de random será dog

# for i in sample(list(range(len(x_train))), 3):
#     titulo = "Mostrando imagen x_train[" + str(i) + "]"
#     titulo = titulo + "-- y_train[" + str(i) + "] = " + str (y_train[i])
#     show_image(x_train[i], titulo)



# PARA MOSTRAR AL PERRO, con imshow
# def mostrar_perro(x_train, y_train):
#     indices_perros = np.where(y_train == 5)[0]  # np.where entiendo que es de asignación

#     # indice1 es el primer indice encontrado
#     indice1 = indices_perros[0]

#     # extraemos la imagen
#     imagen_perro = x_train[indice1]

#     # esto genera la visualizacion
#     plt.figure()
#     plt.suptitle("Mostrando perro")
#     plt.imshow(imagen_perro)
#     plt.show()



#
# FUNCIONES PARA HACER LAS GRÁFICAS
#

def plot_history(history, title=None, show=True, save_file_name=None):
    '''
        * history: el objeto history que devuelve model.fit()
        * title: texto para el título de la figura
        * show: ponlo a False para que no se muestre la figura por pantalla
            Si está a True, utiliza plt.show(block=False), al final de la función, para que
                no se pare la ejecución mientras se muestra la imagen
            Si deseas que se creen las imágenes y queden abiertas mientras sigue la ejecución,
                tendrás que devolver las figuras a la función principal para que no "mueran" al
                salir del scope actual.
        * save_file_name: nombre del archivo donde guardar la figura (ha de ser un .pdf)
    '''

    accuracy = history[0]
    loss = history[1]
    val_accuracy = history[2]
    val_loss = history[3]

    # fig cubre toda la figura, ax1 solo la parte entre ejes
    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Epoch')

    ax1.set_ylabel('Accuracy', color='r')
    ax1.plot(accuracy, 'r--', label='train_acc')   # r--: red line
    ax1.plot(val_accuracy, 'r-', label='val_acc')  # r-: red dashed line
    ax1.tick_params(axis='y', labelcolor='r')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Loss', color='b')
    ax2.plot(loss, 'b--', label='train_loss')
    ax2.plot(val_loss, 'b-', label='val_loss')
    ax2.tick_params(axis='y', labelcolor='b')

    plt.title((title if title else "")+' Training history ')
    fig.legend(loc='center left', bbox_to_anchor=(0.66, 0.52))  # mostrar leyenda
    fig.tight_layout()  # para que no queden recortadas algunas de las etiquetas
    
    if save_file_name:
        plt.savefig(save_file_name)
    # if show:
    #     plt.show(block=True)
    plt.close()


# Funciona para representar la matriz de confusion con Matplotlib
def plot_confusion_matrix(matriz, titulo, save_file_name):

    clases = ["Avion", "Coche", "Pajaro", "Gato", "Ciervo",
              "Perro", "Rana", "Caballo", "Barco", "Camion"]

    plt.figure(figsize=(10, 8))

    # Representar la matriz mediante colores
    plt.imshow(matriz, cmap="Blues")
    plt.colorbar()

    # Nombres de los ejes
    plt.xlabel("Clase predicha")
    plt.ylabel("Clase real")
    plt.title(titulo)

    # Colocar las categorias en los ejes
    plt.xticks(range(10), clases, rotation=45)
    plt.yticks(range(10), clases)

    # Escribir los valores dentro de cada casilla
    for i in range(10):
        for j in range(10):

            if matriz[i, j] > matriz.max() / 2:
                color = "white"
            else:
                color = "black"

            plt.text(j, i, str(matriz[i, j]),
                     ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(save_file_name)
    plt.close()

def plot_grouped_bars(results, errors, xlabels, title, y1log=False, y2log=False, show=True, save_file_name=None):
    '''
        * results: lista con los valores (medios) de accuracy y tiempo
        * errors: lista con los márgenes de error (max-media y media-min) de accuracy y tiempo
        * xlabels: lista con las etiquetas del eje x
        * title: texto para el título de la figura
        * y1log e y2log: ponlos a True para emplear escala logarítmica
        * show: ponlo a False para que no se muestre la figura por pantalla
        * save_file_name: nombre del archivo donde guardar la figura (ha de ser un .pdf)
    '''

    # Preparar los valores a mostrar en un dataframe
    df = pd.DataFrame(results, columns=['accuracy', 'time'])
    # NUEVO: he añadido el figsize(14,6) porque sino los nombres de las arquitecturas se superponian entre ellas, he visto que con el figsize solucionaba este problema
    ax = df.plot(kind='bar', secondary_y=['time'], figsize=(14,6), rot=0, yerr=errors)
    ax.right_ax.set_ylabel('time')
    ax.set_ylabel('accuracy')

    # Calcular mínimo del eje izquierdo (accuracy)
    min_acc = df['accuracy'].min()
    min_y1 = np.floor(min_acc*10)/10
    if min_y1 + 0.05 > min_acc:
        min_y1 = max(0, min_y1 - 0.05)
    ax.set_ylim(bottom=min_y1)

    # Calcular mínimo del eje derecho (time, que a menudo será 0)
    min_t = df['time'].min()
    min_y2 = np.floor(min_t/5)*5
    if min_y2 + 10 > min_t:
        min_y2 = max(0, min_y2 - 10)
    ax.right_ax.set_ylim(bottom=min_y2)

    if y1log:
        ax.set_yscale('log')
    if y2log:
        ax.right_ax.set_yscale('log')
    ax.set_xticks(range(len(results)), xlabels)
    plt.title(title)
    # Si no coloca la leyenda en un buen lugar puedes fijarla tú aquí: 
    #ax.legend(loc='lower right')
    
    if save_file_name:
        plt.savefig(save_file_name)
#   if show:
#       plt.show(block=True) #utiliza block=False para que no se pare la ejecución

        # Si deseas que se creen las imágenes y queden abiertas mientras sigue la ejecución,
        # tendrás que hacer return del plot a la función principal para que no "mueran" al salir
    plt.close()


#
# FUNCIONES GENERALES PARA ENTRENAR MLPs Y MOSTRAR LOS RESULTADOS
#

def load_cifar10():

    # Cargar los datos, divididos entre entrenamiento y test
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    # Escalar las imagenes al rango [0,1] nada más cargar es lo típico:
    #x_train = np.asarray(x_train) / 255.0
    #x_test = np.asarray(x_test) / 255.0
    # Pero nosotros vamos a escalar diferente según la activación, usando una capa en el modelo

    # Convertir las etiquetas a matrices categóricas
    y_train = keras.utils.to_categorical(np.asarray(y_train), 10)
    y_test = keras.utils.to_categorical(np.asarray(y_test), 10)

    return (x_train, y_train), (x_test, y_test)

# la paciencia y el epoch son los parametros que hay que tocar
def defntest_model(x_train, y_train, x_test, y_test, batch_size=128, verbose=True,
                   layers=[("Flaten",), ("Dense", 128), ("sigmoid", ), ("Dense", 64, ), ("sigmoid", ), ],
                   scaling=[0, 1], kernel_initializer="glorot_uniform",
                   epochs=50, learning_rate=0.001, patience=1, repetitions=1,
                   model_file_name=None, fig_file_name=None, show_fig=True, label=None):
    '''
    El parámetro layers es una lista con una tupla para cada capa
    Realiza [repetitions] entrenamientos independientes (modelos creados de cero)
    Acumula y promedia el history para su ploteado, devuelve las tasas de acierto y tiempos min, max y avg
    Nota: el promediado de los valores de accuracy y tiempo es útil para comparar entre modelos, y el
          promediado de los histories es útil para estimar el número de épocas ideales pero es engañoso
          para evaluar la calidad de un entrenamiento ya que esconde los posibles vaivenes de accuracy y loss
          Idealmente, se dibujaría el history promedio y uno o más de los individuales para informar mejor.
    '''

    assert(repetitions >= 1)
    
    activaciones = ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "selu", "mish", "swish", ]
    histories = []
    total_time = 0.0
    total_score = 0.0
    min_time = 9999.9
    min_score = 9999.9
    max_time = 0.0
    max_score = 0.0
    
    first = True
    # matriz de confusion de 10x10
    matriz = np.zeros((10, 10), dtype=int)
    # esto es es para acumular los resultados de todos los entrenamientos

    for _ in range(repetitions):
        # Iniciar un modelo secuencial, siempre con una capa de entrada y otra de reescalado
        model = keras.models.Sequential()
        model.add(Input(x_train[0].shape))
        model.add(Rescaling(scale=(scaling[1]-scaling[0])/255.0, offset=scaling[0]))
        # Añadir el resto de capas descritas por la configuración que se le pasa
        for layer in layers:
            if layer[0] == "Flaten":
                model.add(Flatten())
            elif layer[0] == "Dense":  
                model.add(Dense(layer[1], kernel_initializer=kernel_initializer))
            elif layer[0] == "BN":
                model.add(BatchNormalization())
            elif layer[0] == "DO":
                model.add(Dropout(layer[1]))
            elif layer[0] in activaciones:
                model.add(Activation(layer[0]))

            # CÓDIGO ANTIGUO
            # elif layer[0] == "Conv2D":
            #     model.add(Conv2D(layer[1], kernel_size=(3, 3)))

            # CÓDIGO NUEVO
            # Explicacion de esto: sin esto cada convolucion de 3x3 reduciria las dimensiones de la imagen
            # y eso hace que nos quedemos sin suficiente espacio si lo usamos muchas veeces
            # El padding="same" añade un borde de ceros para conservar las dimensiones especiales
            # cuando el desplazamiento es 1
            elif layer[0] == "Conv2D":
                if len(layer) == 3:
                    model.add(Conv2D(layer[1], kernel_size=(3, 3), padding=layer[2]))
                else:
                    model.add(Conv2D(layer[1], kernel_size=(3, 3)))
            
            elif layer[0] == "MaxPooling2D":
                model.add(MaxPooling2D(pool_size=layer[1]))

            # CODIGO NUEVO TAMBIEN
            # Explicacion de esto:
            # En una de las fuentes que uso de inspiracion para hacer una arquitectura, la de Yogesh Gajjar,
            # aplicamos la tecnica Global Average Pooling.
            # Esa tecnica calcula la media de cada mapa de características, reduciendo el numero de valores que recibe la capa dense.
            # Este seria el elif de esa tecnica
            elif layer[0] == "GlobalAveragePooling2D":
                model.add(GlobalAveragePooling2D())
            else:
                print("Parámetro desconocido en configuraciones: "+str(layer[0]))
        # Cerrar siempre con la capa de salida softmax
        model.add(Dense(10, activation="softmax"))

        model.compile(loss="categorical_crossentropy", metrics=["accuracy"],
                      optimizer=Adam(learning_rate=learning_rate))

        if first:
            model.summary()
            first = False

        callbacks = []
        if patience>0:
            callbacks.append([EarlyStopping(monitor='val_accuracy', patience=patience, restore_best_weights=True)])

        start = time.time()
        history = model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs,
                            validation_split=0.1, callbacks=callbacks, verbose=verbose)
        fit_time = time.time() - start

        test_score = model.evaluate(x_test, y_test, verbose=verbose)
        print("Test accuracy, test loss and fit time:", test_score[1], test_score[0], fit_time)

        ## ------

        # Esto es lo nuevo
        # Obtener las prediccioens del modelo
        predicciones = model.predict(x_test, verbose=0)

        clases_predichas = np.argmax(predicciones, axis=1)
        clases_reales = np.argmax(y_test, axis=1)

        

        # esto recorre todas las imagenes de test
        for i in range(len(clases_reales)):
            real = clases_reales[i]
            predicha = clases_predichas[i]

            matriz[real, predicha] += 1

        ## -------

        # Acumular histories para promediar antes de plotear
        histories.append(np.asarray(list(history.history.values())))
        
        if min_time > fit_time:
            min_time = fit_time
        if max_time < fit_time:
            max_time = fit_time

        if min_score > test_score[1]:
            min_score = test_score[1]
        if max_score < test_score[1]:
            max_score = test_score[1]
        
        total_time = total_time + fit_time
        total_score = total_score + test_score[1]

    # Obtener la longitud máxima de las historias
    max_epocas = max(arr.shape[1] for arr in histories)
    # Rellenar las historias con el último valor para que todas tengan la misma longitud 
    arrays_padded = [np.pad(arr, ((0, 0), (0, max_epocas - arr.shape[1])), mode='edge') for arr in histories]
    # Promediar historias
    historia_promedio = np.mean(np.stack(arrays_padded), axis=0)
    
    plot_history(historia_promedio, label, show=show_fig, save_file_name=fig_file_name)

    if fig_file_name:
            plot_confusion_matrix(matriz, label, "MC_" + fig_file_name)
            # esto le pasa la matriz que hemos acumulado, el nombre de los entreamientos, y el nombre del pdf donde esta la matriz

    if model_file_name:
        model.save(model_file_name)
    
    return (min_score, total_score/repetitions, max_score), (min_time, total_time/repetitions, max_time)
    

def train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=1, title="Results", save_file_name=None):
    '''
    Entrena múltiples modelos, en función de la configuración que se le pasa, y muestra los resultados en una gráfica de barras.
    
    Formato para una configuración (ver ejemplos en el ejercicio 2):
        {
            "layers": [("nombre_capa", parámetros opcionales según el tipo de capa), ...] 
            "scaling": [valor_inferior, valor_superior],
            "kernel_initializer": "nombre_inicialzador", 
            "batch_size": entero,
            "learning_rate": real, 
            "epochs": entero,
            "label": "título", # para la gráfica de evolución del entrenamiento y la etiqueta del eje X en la gráfica de barras
            "fig_file_name": "fichero.pdf", # nombre del archivo donde guardar la gráfica de evolución del entrenamiento 
        }
    '''
    results = []
    avgs_acc = []
    mins_acc = []
    maxs_acc = []
    avgs_t = []
    mins_t = []
    maxs_t = []
    xlabels = []

    for cfg in configs: 
        accs, times = defntest_model(x_train, y_train, x_test, y_test, **cfg, repetitions=repetitions)
        mins_acc.append(accs[0])
        avgs_acc.append(accs[1])
        maxs_acc.append(accs[2])
        mins_t.append(times[0])
        avgs_t.append(times[1])
        maxs_t.append(times[2])
        results.append((accs[1], times[1]))
        xlabels.append(cfg["label"])

    errors = {
        'accuracy': [ np.array(avgs_acc) - np.array(mins_acc), np.array(maxs_acc) - np.array(avgs_acc) ],
        'time': [ np.array(avgs_t) - np.array(mins_t), np.array(maxs_t) - np.array(avgs_t) ]
    }

    plot_grouped_bars(results, errors, xlabels, title, show=True, save_file_name=save_file_name)


#
# FUNCIONES PARA LOS EJERCICIOS
#

def ejercicio1(x_train, y_train, x_test, y_test):
    # epoch es el valor que por defecto en la plantilla esta a 100 y hay que cambiar segun lo que aparece en la grafica
    defntest_model(x_train, y_train, x_test, y_test, epochs=100,
                   layers=[("Flaten",), ("Dense", 128), ("sigmoid", ), ("Dense", 64, ), ("sigmoid", ), ],
                   fig_file_name="128+64_Sigm_EP100.pdf")


def ejercicio2(x_train, y_train, x_test, y_test):

    configs = [
        # batch_size
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 16,
            "learning_rate": 0.001,
            "label": "BS 16",
            "fig_file_name": "2x128_Sigm_BS16.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 32,
            "learning_rate": 0.001,
            "label": "BS 32",
            "fig_file_name": "2x128_Sigm_BS32.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 128,
            "learning_rate": 0.001,
            "label": "BS 128",
            "fig_file_name": "2x128_Sigm_BS128.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "BS 256",
            "fig_file_name": "2x128_Sigm_BS256.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 512,
            "learning_rate": 0.001,
            "label": "BS 512",
            "fig_file_name": "2x128_Sigm_BS512.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 1024,
            "learning_rate": 0.001,
            "label": "BS 1024",
            "fig_file_name": "2x128_Sigm_BS1024.pdf",
        },
    ]
    train_many_and_plot(
        x_train, y_train, x_test, y_test, 
        configs, 
        repetitions=3,
        title="2x128 Sigmoid, variando BS",
        save_file_name="comp_2x128_Sigm_BS.pdf"
    )

    configs = [
        # learning_rate
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.05,
            "label": "LR 0.05",
            "fig_file_name": "2x128_Sigm_LR05.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "LR 0.001",
            "fig_file_name": "2x128_Sigm_LR001.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.0005,
            "label": "LR 0.0005",
            "fig_file_name": "2x128_Sigm_LR0005.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.0001,
            "label": "LR 0.0001",
            "fig_file_name": "2x128_Sigm_LR0001.pdf",
        },
    ]
    train_many_and_plot(
        x_train, y_train, x_test, y_test, 
        configs,
        repetitions=3,
        title="2x128 Sigmoid, variando LR",
        save_file_name="comp_2x128_Sigm_LR.pdf"
    )


def ejercicio3(x_train, y_train, x_test, y_test):

    # MODELOS DE 2 CAPAS OCULTAS

    configs = [
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "Sigmoid",
            "show_fig": False,
            "fig_file_name": "2x128_Sigmoid.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "ReLU",
            "show_fig": False,
            "fig_file_name": "2x128_ReLU.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "lecun_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "SELU",
            "show_fig": False,
            "fig_file_name": "2x128_SELU.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "Mish",
            "show_fig": False,
            "fig_file_name": "2x128_Mish.pdf",
        },
    ]

    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="2x128 - Funciones de activacion",
        save_file_name="comp_2x128.pdf"
    )


    # MODELOS DE 4 CAPAS OCULTAS

    configs = [
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "Sigmoid",
            "show_fig": False,
            "fig_file_name": "4x128_Sigmoid.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "ReLU",
            "show_fig": False,
            "fig_file_name": "4x128_ReLU.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "lecun_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "SELU",
            "show_fig": False,
            "fig_file_name": "4x128_SELU.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "Mish",
            "show_fig": False,
            "fig_file_name": "4x128_Mish.pdf",
        },
    ]

    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="4x128 - Funciones de activacion",
        save_file_name="comp_4x128.pdf"
    )


    # MODELOS DE 8 CAPAS OCULTAS

    configs = [
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", ),
                       ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "Sigmoid",
            "show_fig": False,
            "fig_file_name": "8x128_Sigmoid.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", ),
                       ("Dense", 128), ("relu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "ReLU",
            "show_fig": False,
            "fig_file_name": "8x128_ReLU.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", ),
                       ("Dense", 128), ("selu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "lecun_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "SELU",
            "show_fig": False,
            "fig_file_name": "8x128_SELU.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", ),
                       ("Dense", 128), ("mish", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "Mish",
            "show_fig": False,
            "fig_file_name": "8x128_Mish.pdf",
        },
    ]

    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="8x128 - Funciones de activacion",
        save_file_name="comp_8x128.pdf"
    )



    # para el ejercicio 4 como puedo elegir voy a usar estos modelos:
    # - sigmoid
    # - relu
    # - sigmoid
    # - relu


def ejercicio4(x_train, y_train, x_test, y_test):

    # MODELOS DE 4 CAPAS CON BATCH NORMALIZATION
    configs = [
            {
                "layers": [("Flaten", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("sigmoid", )],
                "scaling": [0, 1],
                "kernel_initializer": "glorot_normal",
                "batch_size": 256,
                "learning_rate": 0.001,
                "label": "Sigmoid BN",
                "show_fig": False,
                "fig_file_name": "4x128_Sigmoid_BN.pdf",
            },
            {
                "layers": [("Flaten", ),
                        ("Dense", 128), ("BN", ), ("relu", ),
                        ("Dense", 128), ("BN", ), ("relu", ),
                        ("Dense", 128), ("BN", ), ("relu", ),
                        ("Dense", 128), ("relu", )],
                "scaling": [-2, 2],
                "kernel_initializer": "he_normal",
                "batch_size": 256,
                "learning_rate": 0.001,
                "label": "ReLU BN",
                "show_fig": False,
                "fig_file_name": "4x128_ReLU_BN.pdf",
            },
    ]
    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="4x128 - Batch Normalization",
        save_file_name="comp_4x128_BN.pdf"
    )

    # MODELOS DE 8 CAPAS CON BATCH NORMALIZATION
    configs = [
        {
                "layers": [("Flaten", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("BN", ), ("sigmoid", ),
                        ("Dense", 128), ("sigmoid", )],
                "scaling": [0, 1],
                "kernel_initializer": "glorot_normal",
                "batch_size": 256,
                "learning_rate": 0.001,
                "label": "Sigmoid BN",
                "show_fig": False,
                "fig_file_name": "8x128_Sigmoid_BN.pdf",
        },
        {
            "layers": [("Flaten", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("BN", ), ("relu", ),
                    ("Dense", 128), ("relu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "ReLU BN",
            "show_fig": False,
            "fig_file_name": "8x128_ReLU_BN.pdf",
        },
    ]
    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="8x128 - Batch Normalization",
        save_file_name="comp_8x128_BN.pdf"
    )


def ejercicio5(x_train, y_train, x_test, y_test):

    # MODELOS DE 4 CAPAS SIN BN Y CON DROPOUT (de 0.2 y 0.5 para probar, esto quita un 20% y 50%)

    configs = [
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("relu", ), ("DO", 0.2),
                       ("Dense", 128), ("relu", ), ("DO", 0.2),
                       ("Dense", 128), ("relu", ), ("DO", 0.2),
                       ("Dense", 128), ("relu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "DO 0.2",
            "show_fig": False,
            "fig_file_name": "4x128_ReLU_DO02.pdf",
        },
        {
            "layers": [("Flaten", ),
                       ("Dense", 128), ("relu", ), ("DO", 0.5),
                       ("Dense", 128), ("relu", ), ("DO", 0.5),
                       ("Dense", 128), ("relu", ), ("DO", 0.5),
                       ("Dense", 128), ("relu", )],
            "scaling": [-2, 2],
            "kernel_initializer": "he_normal",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "DO 0.5",
            "show_fig": False,
            "fig_file_name": "4x128_ReLU_DO05.pdf",
        },
    ]
    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="4x128 ReLU -Dropout sin BN",
        save_file_name="comp_SIN_BN.pdf"
    )


    # MODELOS DE 4 CAPAS CON BN Y DROPOUT
    configs = [
        {
                    "layers": [("Flaten", ),
                               ("Dense", 128), ("BN", ), ("relu", ), ("DO", 0.2),
                               ("Dense", 128), ("BN", ), ("relu", ), ("DO", 0.2),
                               ("Dense", 128), ("BN", ), ("relu", ), ("DO", 0.2),
                               ("Dense", 128), ("relu", )],
                    "scaling": [-2, 2],
                    "kernel_initializer": "he_normal",
                    "batch_size": 256,
                    "learning_rate": 0.001,
                    "label": "BN + DO 0.2",
                    "show_fig": False,
                    "fig_file_name": "4x128_ReLU_BN_DO02.pdf",
        },
        {
                    "layers": [("Flaten", ),
                               ("Dense", 128), ("BN", ), ("relu", ), ("DO", 0.5),
                               ("Dense", 128), ("BN", ), ("relu", ), ("DO", 0.5),
                               ("Dense", 128), ("BN", ), ("relu", ), ("DO", 0.5),
                               ("Dense", 128), ("relu", )],
                    "scaling": [-2, 2],
                    "kernel_initializer": "he_normal",
                    "batch_size": 256,
                    "learning_rate": 0.001,
                    "label": "BN + DO 0.5",
                    "show_fig": False,
                    "fig_file_name": "4x128_ReLU_BN_DO05.pdf",
        },
        
    ]
    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="4x128 RELU - Dropout con BN",
        save_file_name="comp_CON_BN.pdf"
    )



def ejercicio6(x_train, y_train, x_test, y_test):

    defntest_model(
        x_train, y_train, x_test, y_test,
        layers=[
            # bloques convolucionales
            ("Conv2D", 16), ("relu", ),
            ("MaxPooling2D", (2, 2)),

            ("Conv2D", 32), ("relu", ),
            ("MaxPooling2D", (2, 2)),

            ("Flaten", ),
            ("Dense", 128), ("relu", )
        ],
        scaling=[0, 1],
        batch_size=128,
        learning_rate=0.001,
        epochs=50,
        repetitions=5, 
        show_fig=False,
        fig_file_name="CNN_Prueba1.pdf"
    )



# =======
# ESTRUCTURA y EXPLICACIÓN FUNCIÓN BASE y algunas aclaraciones sobre las arquitecturas en las que me baso.
# =======

# configs contendrá un diccionario por cada arquitectura que pruebe
# repetitions=3 entrenará cada arquitectura 3 veces (uso 3 porque en el ejercicio 3 creo que era en el enunciado ponia que era lo mas recomendable)
# train_many_and_plot llama a defntest_model para cada config y genera la tabla comparativa de acierto y tiempo

# Todo eso que he dicho antes es la arquitectura de la función, y me va a permitir poder entrenar las CNN con las diferentes arquitecturas
# Las arquitecturas que he elegido son un poco de todo, están todas explicadas en la memoria
# pero es básicamente usar el codigo del ejercicio 6 como referencia (que mas simple no puede ser),
# y realizar el resto de arquitecturas basándome en un articulo de Medium, un modelo de Kaggle que he encontrado por internet,
# y un repo de github que encontré anoche pero que usaré algunas cosas de eso porque no cumple con las restricciones del enunciado.

# Igualmente, todo esto está mejor explicado en la memoria de la práctica, esto son solamente comentarios explicativos por si me olvido de algo poder recordarlo leyendo esto

def ejercicio7(x_train, y_train, x_test, y_test):
    
    configs = [

        # ARQUITECTURA 1 - Ejercicio 6 básico (luego quizás lo cambie si veo que es poco)
        # La primera arquitectura será la que he usado para el ejercicio 6, sé que es muy simple
        # pero he pensado que así de primeras es la que mejor nos va a servir para comprobar si las modificaciones
        # que haga después realmente mejoran el rendimiento
        {
            "layers": [
                ("Conv2D", 16), ("relu", ),
                ("MaxPooling2D", (2, 2)),

                ("Conv2D", 32), ("relu", ),
                ("MaxPooling2D", (2, 2)),

                ("Flaten", ),
                ("Dense", 128), ("relu", )
            ],
            "scaling": [0, 1],
            "batch_size": 128,
            "learning_rate": 0.001,
            "epochs": 50,
            "patience": 5,  # añado esto porque por defecto está a 1 si no me equivoco y es muy poco para estos modelos
            "label": "CNN Base",
            "show_fig": False,
            "fig_file_name": "CNN_Base.pdf"
        },

        # ARQUITECTURA 2 - CNN basada en Medium (enlace en la memoria "Building an Image Classifier with CNNs: A Practical Guide Using CIFAR-10")
                # Esta arquitectura pretende:
                # - Aumentar los filtros
                # - Añadir una tercera convolucion
                # - Reducir las neuronas de la capa Dense
        {
            "layers": [
                ("Conv2D", 32), ("relu", ),
                ("MaxPooling2D", (2, 2)),

                ("Conv2D", 64), ("relu", ),
                ("MaxPooling2D", (2, 2)),

                # Añado otra convolucion de 64 filtros con RELU sin MaxPooling
                ("Conv2D", 64), ("relu", ),
    

                ("Flaten", ),
                ("Dense", 64), ("relu", )
            ],
            "scaling": [0, 1],
            "batch_size": 128,
            "learning_rate": 0.001,
            "epochs": 50,
            "patience": 5,
            "label": "CNN Medium",
            "show_fig": False,
            "fig_file_name": "CNN_Medium.pdf"
        },

        # ARQUITECTURA 3 - CNN Medium + Batch Normalization

        {
            "layers": [
                ("Conv2D", 32), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)),

                ("Conv2D", 64), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)),

                ("Conv2D", 64), ("relu", ), ("BN", ),
    
                ("Flaten", ),
                ("Dense", 64), ("relu", )
            ],
            "scaling": [0, 1],
            "batch_size": 128,
            "learning_rate": 0.001,
            "epochs": 50,
            "patience": 5,
            "label": "CNN Medium + BN",
            "show_fig": False,
            "fig_file_name": "CNN_Medium_BN.pdf"
        },

        # AQUITECTURA 4 - CNN Medium + BN + Dropout
        # Esta arquitectura la he elegido para saber si al desactivar aleatoriamente el 25%
        # de las activaciones durante el entrenamiento reduce el sobreajuste y mejora la generalización
        {
            "layers": [
                ("Conv2D", 32), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                ("Conv2D", 64), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                ("Conv2D", 64), ("relu", ), ("BN", ),
    
                ("Flaten", ),
                ("Dense", 64), ("relu", ), ("DO", 0.25)
            ],
            "scaling": [0, 1],
            "batch_size": 128,
            "learning_rate": 0.001,
            "epochs": 50,
            "patience": 5,
            "label": "CNN Medium + BN + DO",
            "show_fig": False,
            "fig_file_name": "CNN_Medium_BN_DO.pdf"
        },
        
        # ARQUITECTURA 5 - CNN Kaggle adaptada (la fuente y todo eso esta en la parte de bibliografia de la memoria)
        # Esta es una adaptación de la arquitectura del repositorio de github que uso como fuente pero
        # eliminando la segunda convolucion del primer bloque para cumplir la restricción del enunciado sobre el primer pooling
        {
            "layers": [
                # Primer bloque
                ("Conv2D", 32, "same"), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                # Segundo bloque
                ("Conv2D", 64, "same"), ("relu", ), ("BN", ),
                ("Conv2D", 64, "same"), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                # Tercer bloque
                ("Conv2D", 128, "same"), ("relu", ), ("BN", ),
                ("Conv2D", 128, "same"), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                # Clasificacion
                ("Flaten", ),
                ("Dense", 128), ("relu", ), ("DO", 0.25)
            ],
            "scaling": [0, 1],
            "batch_size": 128,
            "learning_rate": 0.001,
            "epochs": 50,
            "patience": 5,
            "label": "CNN Kaggle",
            "show_fig": False,
            "fig_file_name": "CNN_Kaggle.pdf"
        },


        # ARQUITECTURA 6 - CNN Kaggle + GAP
        # Explicacion:
        # En esta arquitectura sustituyo la capa Flaten por Global Average Pooling (la tecnica que he explicado más arriba en el código)
        # El objetivo de esto es reducir el numero de parametros y evitar el sobreajuste sin comprometer la capacidad de clasificacion del modelo
        {
            "layers": [
                # Primer bloque
                ("Conv2D", 32, "same"), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                # Segundo bloque
                ("Conv2D", 64, "same"), ("relu", ), ("BN", ),
                ("Conv2D", 64, "same"), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                # Tercer bloque
                ("Conv2D", 128, "same"), ("relu", ), ("BN", ),
                ("Conv2D", 128, "same"), ("relu", ), ("BN", ),
                ("MaxPooling2D", (2, 2)), ("DO", 0.25),

                # Clasificacion
                ("GlobalAveragePooling2D", ),
                ("Dense", 128), ("relu", ), ("DO", 0.25)
            ],
            "scaling": [0, 1],
            "batch_size": 128,
            "learning_rate": 0.001,
            "epochs": 50,
            "patience": 5,
            "label": "CNN Kaggle + GAP",
            "show_fig": False,
            "fig_file_name": "CNN_Kaggle_GAP.pdf"
        },

    ]

    train_many_and_plot(
        x_train, y_train, x_test, y_test,
        configs,
        repetitions=3,
        title="Comparacion de arquitecturas CNN",
        save_file_name="comp_CNN.pdf"
    )


# main
if __name__ == "__main__":

    (x_train, y_train), (x_test, y_test) = load_cifar10()

    #ejercicio1(x_train, y_train, x_test, y_test)

    #ejercicio2(x_train,y_train,x_test,y_test)

    #ejercicio3(x_train,y_train,x_test,y_test)
    
    #ejercicio4(x_train,y_train,x_test,y_test)

    #ejercicio5(x_train,y_train,x_test,y_test)

    #ejercicio6(x_train, y_train, x_test, y_test)

    ejercicio7(x_train, y_train, x_test, y_test)

