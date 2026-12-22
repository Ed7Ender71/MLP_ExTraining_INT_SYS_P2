"""Sistemas Inteligentes · Práctica 2 · Eduardo Ortiz Botella.

Desde la terminal del entorno de TensorFlow:
  python Eduardo_Ortiz_Botella.py                 # tarea final, incluida su referencia
  python Eduardo_Ortiz_Botella.py --ejercicio 6   # solo la CNN básica
  python Eduardo_Ortiz_Botella.py --todo          # empieza por las CNN y completa los MLP
  python Eduardo_Ortiz_Botella.py --prueba        # prueba corta, directorio separado

Se puede repetir el comando para continuar. Para empezar de cero, usa --salida
con otro directorio. La carpeta de resultados se crea al lado del programa.
Basado en la plantilla de SI de la UA y las configuraciones de los ejercicios 1-6.
Apoyo de ChatGPT en la organización de las pruebas, las CNN y el análisis.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")  # Guardar los gráficos sin abrir ventanas que detengan el lote.
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

CLASES = ["avión", "coche", "pájaro", "gato", "ciervo",
          "perro", "rana", "caballo", "barco", "camión"]
SEMILLAS = (71, 72, 73)
AZUL, VERDE, TINTA = "#2454A4", "#078074", "#142C46"


def load_cifar10():
    from tensorflow import keras
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    # Las imágenes conservan el tipo uint8 hasta entrar en Rescaling.
    return (x_train, keras.utils.to_categorical(y_train, 10),
            x_test, keras.utils.to_categorical(y_test, 10))


def config(nombre, capas, lote=128, lr=0.001, escala=(0, 1),
           inicializador="glorot_uniform", epocas=50, paciencia=1):
    return dict(nombre=nombre, capas=capas, lote=lote, lr=lr, escala=escala,
                inicializador=inicializador, epocas=epocas, paciencia=paciencia)


def capas_mlp(n, activacion, bn=False, dropout=0):
    # Se conserva la colocación de BN y Dropout de los ejercicios 4 y 5.
    capas = [("Flatten",)]
    for i in range(n):
        capas.append(("Dense", 128))
        if bn and i < n - 1:
            capas.append(("BN",))
        capas.append((activacion,))
        if dropout and i < n - 1:
            capas.append(("DO", dropout))
    return capas


def ejercicio1():
    # Sin parada anticipada para poder ver las 100 épocas. Se guarda el mejor estado.
    return [config("E1_100", [("Flatten",), ("Dense", 128), ("sigmoid",),
                              ("Dense", 64), ("sigmoid",)], epocas=100, paciencia=100)]


def ejercicio2():
    capas = capas_mlp(2, "sigmoid")
    lotes = [config(f"BS_{b}", capas, lote=b) for b in (16, 32, 128, 256, 512, 1024)]
    tasas = [config(f"LR_{lr}", capas, lote=256, lr=lr)
             for lr in (0.05, 0.001, 0.0005, 0.0001)]
    return lotes + tasas


def mlp(n, activacion, bn=False, dropout=0):
    nombre = f"{n}x128_{activacion}" + ("_BN" if bn else "")
    if dropout:
        nombre += f"_DO{dropout}"
    ini = {"sigmoid": "glorot_normal", "relu": "he_normal",
           "selu": "lecun_normal", "mish": "he_normal"}
    return config(nombre, capas_mlp(n, activacion, bn, dropout), lote=256,
                  escala=(0, 1) if activacion == "sigmoid" else (-2, 2),
                  inicializador=ini[activacion])


def ejercicio3():
    return [mlp(n, a) for n in (2, 4, 8) for a in ("sigmoid", "relu", "selu", "mish")]


def ejercicio4():
    return [mlp(n, a, bn=True) for n in (4, 8) for a in ("sigmoid", "relu")]


def ejercicio5():
    return [mlp(4, "relu", bn, d) for bn in (False, True) for d in (0.2, 0.5)]


def cnn(nombre, filtros, densa=128, bn=False, dropout=0):
    capas = []
    for cantidad in filtros:
        capas.append(("Conv2D", cantidad))
        if bn:
            capas.append(("BN",))
        capas += [("relu",), ("MaxPooling2D", (2, 2))]
    capas += [("Flatten",), ("Dense", densa), ("relu",)]
    if dropout:
        capas.append(("DO", dropout))
    return config(nombre, capas, paciencia=5)


def ejercicio6():
    # padding valid: 32 -> 30 -> 15 -> 13 -> 6. Flatten recibe 6 x 6 x 32.
    return [cnn("CNN_base", [16, 32])]


def final():
    # Comparar cada cambio con el anterior. Dense256 se compara SOLO con la base.
    # [1] Profundidad y filtros 3x3, adaptación de la idea de Simonyan y Zisserman.
    #     https://arxiv.org/abs/1409.1556
    # [2] BN antes de ReLU: https://proceedings.mlr.press/v37/ioffe15.html
    # [3] Dropout: https://www.jmlr.org/papers/v15/srivastava14a.html
    return ejercicio6() + [
        cnn("CNN_3bloques", [16, 32, 64]),
        cnn("CNN_BN", [16, 32, 64], bn=True),
        cnn("CNN_BN_DO", [16, 32, 64], bn=True, dropout=0.3),
        cnn("CNN_Dense256", [16, 32], densa=256),
        mlp(4, "relu", bn=True, dropout=0.2),  # referencia del ejercicio 5
    ]


def crear_modelo(cfg):
    from tensorflow import keras
    L = keras.layers
    bajo, alto = cfg["escala"]
    modelo = keras.Sequential([keras.Input(shape=(32, 32, 3)),
                               L.Rescaling((alto - bajo) / 255.0, offset=bajo)])
    for tipo, *args in cfg["capas"]:
        if tipo == "Conv2D":
            modelo.add(L.Conv2D(args[0], (3, 3), padding="valid"))
        elif tipo == "MaxPooling2D":
            modelo.add(L.MaxPooling2D(pool_size=args[0]))
        elif tipo == "Flatten":
            modelo.add(L.Flatten())
        elif tipo == "Dense":
            modelo.add(L.Dense(args[0], kernel_initializer=cfg["inicializador"]))
        elif tipo == "BN":
            modelo.add(L.BatchNormalization())
        elif tipo == "DO":
            modelo.add(L.Dropout(args[0]))
        else:
            modelo.add(L.Activation(tipo))
    modelo.add(L.Dense(10, activation="softmax"))
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg["lr"]),
                   loss="categorical_crossentropy", metrics=["accuracy"])
    return modelo


def matriz_confusion(y_test, probabilidades):
    # Cada imagen suma uno en [clase real, clase predicha].
    reales = np.argmax(y_test, axis=1)
    predichas = np.argmax(probabilidades, axis=1)
    matriz = np.zeros((10, 10), dtype=int)
    np.add.at(matriz, (reales, predichas), 1)
    return matriz


def entrenar(cfg, datos, semilla):
    from tensorflow import keras
    x_train, y_train, x_test, y_test = datos
    keras.backend.clear_session()
    keras.utils.set_random_seed(semilla)
    modelo = crear_modelo(cfg)
    # No se emplea el test para decidir la época ni elegir la arquitectura.
    parada = keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                           patience=cfg["paciencia"], restore_best_weights=True)
    inicio = perf_counter()
    hist = modelo.fit(x_train, y_train, batch_size=cfg["lote"], epochs=cfg["epocas"],
                      validation_split=0.1, callbacks=[parada], verbose=2).history
    segundos = perf_counter() - inicio
    hist = {k: list(map(float, hist[k])) for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    mejor = int(np.argmax(hist["val_accuracy"]))
    # Keras antiguo puede terminar por límite de épocas sin restaurar los pesos.
    if getattr(parada, "best_weights", None) is not None:
        modelo.set_weights(parada.best_weights)
    pred = modelo.predict(x_test, batch_size=256, verbose=0)
    if not np.all(np.isfinite(pred)):
        raise ValueError(f"Predicciones no finitas en {cfg['nombre']}")
    matriz = matriz_confusion(y_test, pred)
    return dict(nombre=cfg["nombre"], semilla=semilla, parametros=int(modelo.count_params()),
                epocas=len(hist["accuracy"]), mejor_epoca=mejor + 1,
                validacion=100 * hist["val_accuracy"][mejor],
                test=float(100 * matriz.trace() / matriz.sum()), segundos=segundos,
                historial=hist, matriz=matriz.tolist())


def ejecutar(cfg, datos, semilla, carpeta):
    # Se reutilizan solo repeticiones terminadas con la misma configuración.
    ruta = carpeta / f"{cfg['nombre']}_{semilla}.json"
    ajustes = json.loads(json.dumps(cfg))
    if ruta.exists():
        r = json.loads(ruta.read_text(encoding="utf-8"))
        if r["config"] == ajustes:
            print("Recuperado", ruta.name, flush=True)
            return r
        raise ValueError("Configuración distinta. Elige otra carpeta con --salida.")
    r = entrenar(cfg, datos, semilla)
    r["config"] = ajustes
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(r, allow_nan=False), encoding="utf-8")
    temporal.replace(ruta)
    print(f"Guardado {ruta.name} | test {r['test']:.2f} % | {r['segundos']:.1f} s", flush=True)
    return r

def media(filas, campo):
    return float(np.mean([r[campo] for r in filas]))


def resumen(grupos, carpeta):
    campos = ["nombre", "semilla", "parametros", "epocas", "mejor_epoca", "validacion", "test", "segundos"]
    with (carpeta / "repeticiones.csv").open("w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        escritor.writeheader()
        for filas in grupos.values():
            escritor.writerows(filas)
    with (carpeta / "resumen.csv").open("w", newline="", encoding="utf-8-sig") as f:
        tabla = csv.writer(f)
        tabla.writerow(["modelo", "repeticiones", "parametros", "val_pct", "test_pct",
                        "test_min_pct", "test_max_pct", "tiempo_s", "mejor_epoca_media"])
        for nombre, filas in grupos.items():
            tests = [r["test"] for r in filas]
            tabla.writerow([nombre, len(filas), filas[0]["parametros"],
                            round(media(filas, "validacion"), 4), round(np.mean(tests), 4),
                            round(min(tests), 4), round(max(tests), 4),
                            round(media(filas, "segundos"), 2), round(media(filas, "mejor_epoca"), 2)])


def curvas(filas, ejes):
    # Cada curva fina acaba en su última época real. La media usa las series disponibles.
    for ax, campo, titulo in zip(ejes, ("accuracy", "loss"), ("Acierto (%)", "Pérdida")):
        for clave, color, etiqueta in [(campo, AZUL, "Entrenamiento"), ("val_"+campo, VERDE, "Validación")]:
            valores = np.full((len(filas), max(r["epocas"] for r in filas)), np.nan)
            for i, fila in enumerate(filas):
                serie = np.asarray(fila["historial"][clave]) * (100 if campo == "accuracy" else 1)
                valores[i, :len(serie)] = serie
                ax.plot(np.arange(1, len(serie)+1), serie, color=color, alpha=0.2, lw=0.9)
            ax.plot(np.arange(1, valores.shape[1]+1), np.nanmean(valores, axis=0),
                    color=color, lw=1.8, label=etiqueta, marker="." if valores.shape[1] < 12 else None)
        ax.set(xlabel="Época", ylabel=titulo)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)


def matriz_porcentual(filas):
    cuentas = np.sum([r["matriz"] for r in filas], axis=0)
    return 100 * cuentas / np.maximum(cuentas.sum(axis=1, keepdims=True), 1)


def dibujar_matriz(ax, porcentajes):
    ax.imshow(porcentajes, vmin=0, vmax=100, cmap="Blues")
    ax.set_xticks(range(10), CLASES, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(10), CLASES, fontsize=9)
    ax.set(xlabel="Predicción", ylabel="Clase real")
    for (i, j), valor in np.ndenumerate(porcentajes):
        ax.text(j, i, f"{valor:.1f}", ha="center", va="center", fontsize=8,
                color="white" if valor > 53 else TINTA)
    for borde in ax.spines.values():
        borde.set_visible(False)


def figuras_modelo(nombre, filas, carpeta):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    curvas(filas, ejes)
    fig.suptitle(f"{nombre}  ·  {len(filas)} entrenamientos", color=TINTA)
    fig.savefig(carpeta / f"curvas_{nombre}.pdf")
    plt.close(fig)
    matriz = matriz_porcentual(filas)
    fig, ax = plt.subplots(figsize=(6.3, 6.3), constrained_layout=True)
    dibujar_matriz(ax, matriz)
    ax.set_title(f"{nombre}  ·  test, % por fila", pad=12, color=TINTA)
    fig.savefig(carpeta / f"matriz_{nombre}.pdf")
    plt.close(fig)


def barras(ejes, grupos):
    # Dos escalas separadas para que los segundos y el acierto no se confundan.
    for ax, campo, color, titulo in zip(ejes, ("test", "segundos"), (AZUL, VERDE),
                                         ("Acierto en test (%)", "Tiempo de ajuste (s)")):
        x = np.arange(len(grupos))
        series = [[r[campo] for r in filas] for filas in grupos.values()]
        medias = np.array([np.mean(s) for s in series])
        errores = [medias - [min(s) for s in series], [max(s) for s in series] - medias]
        ax.barh(x, medias, xerr=np.maximum(errores, 0), color=color, height=0.54,
                error_kw={"elinewidth": 1, "capsize": 2, "ecolor": TINTA})
        ax.set_yticks(x, list(grupos) if campo == "test" else [""] * len(x), fontsize=8)
        ax.invert_yaxis()
        ax.set_title(titulo, fontsize=10, color=TINTA)
        ax.set_xlim(0, max(1, max(map(max, series))) * 1.28)
        for i, v in enumerate(medias):
            ax.text(max(series[i]) + ax.get_xlim()[1]*0.02, i, f"{v:.2f}", va="center", fontsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=8)


def elegir(grupos):
    # Desempate por menor tiempo medio, nunca por el test.
    return max(grupos, key=lambda n: (media(grupos[n], "validacion"), -media(grupos[n], "segundos")))


def error_principal(filas):
    matriz = matriz_porcentual(filas)
    np.fill_diagonal(matriz, 0)
    i, j = np.unravel_index(matriz.argmax(), matriz.shape)
    if matriz[i, j] == 0:
        return "No se registraron errores de clasificación."
    return f"Mayor confusión por fila: {CLASES[i]} → {CLASES[j]} ({matriz[i, j]:.2f} %)."


def pagina(pdf, titulo, subtitulo, numero, prueba):
    fig = plt.figure(figsize=(8.27, 11.69))
    marca = "PRUEBA CORTA  /  NO USAR EN LA MEMORIA" if prueba else "SISTEMAS INTELIGENTES     /     PRÁCTICA 2"
    fig.text(0.08, 0.944, marca, size=9, weight="bold", color=VERDE)
    fig.text(0.08, 0.892, titulo, size=19, weight="bold", color=TINTA)
    fig.text(0.08, 0.856, subtitulo, size=10, color=TINTA)
    fig.text(0.08, 0.046, "Eduardo Ortiz Botella     /     CIFAR-10", color=TINTA, size=9)
    fig.text(0.92, 0.046, str(numero), ha="right", color=VERDE, weight="bold")
    return fig


def guardar_pagina(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def informe(grupos, carpeta, prueba):
    # Material para la memoria. Los comentarios de interpretación se redactan aparte.
    secciones = [
        ("01   Épocas", ejercicio1()),
        ("02   Tamaño del lote", ejercicio2()[:6]),
        ("02   Tasa de aprendizaje", ejercicio2()[6:]),
        ("03   Profundidad y activación", ejercicio3()),
        ("04   Batch Normalization", [mlp(n, a, bn) for n in (4, 8)
                                       for a in ("sigmoid", "relu") for bn in (False, True)]),
        ("05   Dropout", [mlp(4, "relu", bn, d) for bn in (False, True) for d in (0, 0.2, 0.5)]),
        ("06–07   Comparación de arquitecturas", final())]
    with PdfPages(carpeta / "resultados.pdf") as pdf:
        num = 0
        for titulo, configs in secciones:
            datos = {c["nombre"]: grupos[c["nombre"]] for c in configs if c["nombre"] in grupos}
            if titulo.startswith("04") and not any(c["nombre"] in grupos for c in ejercicio4()):
                continue
            if titulo.startswith("05") and not all(c["nombre"] in grupos for c in ejercicio5()):
                continue
            if titulo.startswith("06") and "CNN_base" not in grupos:
                continue
            if not datos:
                continue
            num += 1
            if titulo.startswith("01"):
                filas = datos["E1_100"]
                fig = pagina(pdf, titulo, "MLP con dos capas ocultas de 128 y 64 neuronas y activación sigmoide.", num, prueba)
                curvas(filas, [fig.add_axes([.16, .53, .74, .26]), fig.add_axes([.16, .20, .74, .24])])
                valores = np.mean([r["historial"]["val_accuracy"] for r in filas], axis=0)
                fig.text(.09, .11, f"Máximo de la curva media de validación en la época {valores.argmax()+1} "
                         f"({100*valores.max():.2f} %).", color=TINTA, size=10)
                guardar_pagina(pdf, fig)
                continue
            fig = pagina(pdf, titulo, "Las barras muestran la media y las líneas negras, el mínimo y el máximo.", num, prueba)
            barras([fig.add_axes([.295, .48, .285, .31]), fig.add_axes([.63, .48, .285, .31])], datos)
            filas_tabla = [[n, str(rs[0]["parametros"]), f"{media(rs, 'mejor_epoca'):.1f}",
                            f"{media(rs, 'validacion'):.2f}", f"{media(rs, 'test'):.2f}",
                            f"{media(rs, 'segundos'):.2f}"] for n, rs in datos.items()]
            h = .021 * (len(datos)+1)
            ax = fig.add_axes([.08, .405-h, .84, h])
            ax.axis("off")
            tabla = ax.table(cellText=filas_tabla, colLabels=["Modelo", "Parámetros", "Ép. óptima¹",
                             "Val. (%)", "Test (%)", "Tiempo (s)"], colWidths=[.30,.16,.15,.13,.13,.13],
                             bbox=[0,0,1,1], cellLoc="center")
            tabla.auto_set_font_size(False)
            tabla.set_fontsize(8)
            for (i, j), celda in tabla.get_celld().items():
                celda.set_edgecolor("white")
                celda.set_facecolor(TINTA if i == 0 else ("#E7F2F4" if i % 2 else "#F3F6FB"))
                celda.get_text().set_color("white" if i == 0 else TINTA)
            fig.text(.08, .102, "¹ Media de las épocas de máximo acierto en validación de cada repetición.", size=8, color=TINTA)
            ganador = elegir(datos)
            fig.text(.08, .076, f"Mayor acierto medio en validación del grupo: {ganador}.", size=9, color=VERDE)
            guardar_pagina(pdf, fig)

        # Una matriz para la referencia MLP, la base y cada variante CNN.
        for cfg in final():
            n = cfg["nombre"]
            if n not in grupos:
                continue
            num += 1
            filas = grupos[n]
            fig = pagina(pdf, n, f"Test · {len(filas)} repeticiones agrupadas · porcentajes por clase real.", num, prueba)
            dibujar_matriz(fig.add_axes([.18, .38, .65, .43]), matriz_porcentual(filas))
            fig.text(.11, .285, error_principal(filas), color=VERDE, size=10, weight="bold")
            curvas(filas, [fig.add_axes([.12,.115,.33,.13]), fig.add_axes([.59,.115,.33,.13])])
            for ax in fig.axes[-2:]:
                ax.tick_params(labelsize=7)
                ax.set_xlabel("Época", fontsize=8)
                ax.yaxis.label.set_size(8)
                ax.legend(fontsize=6, frameon=False)
            guardar_pagina(pdf, fig)

def seleccionar(tarea):
    funciones = {"1": ejercicio1, "2": ejercicio2, "3": ejercicio3, "4": ejercicio4,
                 "5": ejercicio5, "6": ejercicio6, "7": final}
    if tarea != "todo":
        return funciones[tarea]()
    # Reutilizar la CNN del 6 y el MLP de referencia sin entrenarlos dos veces.
    configs = {}
    for clave in ("7", "1", "2", "3", "4", "5", "6"):
        for cfg in funciones[clave]():
            configs[cfg["nombre"]] = cfg
    return list(configs.values())


def main():
    parser = argparse.ArgumentParser(description="SI · Clasificación de imágenes CIFAR-10")
    opcion = parser.add_mutually_exclusive_group()
    opcion.add_argument("--ejercicio", choices=list("1234567"), default="7")
    opcion.add_argument("--todo", action="store_true", help="CNN primero y después los ejercicios MLP")
    parser.add_argument("--salida", type=Path, default=Path(__file__).resolve().parent / "resultados_SI")
    parser.add_argument("--prueba", action="store_true", help="Una época con una muestra, sin valor experimental")
    args = parser.parse_args()
    carpeta = args.salida / "prueba" if args.prueba else args.salida
    carpeta.mkdir(exist_ok=True, parents=True)
    tarea = "todo" if args.todo else args.ejercicio
    configs = seleccionar(tarea)
    semillas = SEMILLAS[:1] if args.prueba else SEMILLAS
    try:
        import tensorflow as tf
    except ModuleNotFoundError as e:
        if e.name != "tensorflow":
            raise
        parser.error("TensorFlow no está instalado en este intérprete. En WSL activa tu entorno con source ~/tensorflow/bin/activate")
    gpu = tf.config.list_physical_devices("GPU")
    print("TensorFlow", tf.__version__, "| GPU:", gpu or "sin detectar, se usará la CPU", flush=True)
    print("Resultados en", carpeta.resolve(), flush=True)
    datos = load_cifar10()
    if args.prueba:
        datos = tuple(x[:1024] if i < 2 else x[:256] for i, x in enumerate(datos))
        for cfg in configs:
            cfg["epocas"] = 1
        print("PRUEBA CORTA. No utilizar estos resultados para sacar conclusiones.")
    # Cada tarea conserva su propio informe. Los JSON sirven para reanudar y se
    # comparten entre tareas, por ejemplo, la CNN básica del 6 y de la final.
    destino = carpeta if tarea == "todo" else carpeta / ("ejercicio_" + tarea)
    destino.mkdir(exist_ok=True)
    grupos = {}
    total = len(configs) * len(semillas)
    paso = 0
    for cfg in configs:
        nombre = cfg["nombre"]
        filas = []
        for semilla in semillas:
            paso += 1
            print(f"\n[{paso}/{total}] {nombre} | semilla {semilla}", flush=True)
            filas.append(ejecutar(cfg, datos, semilla, carpeta))
        grupos[nombre] = filas
        resumen(grupos, destino)
        figuras_modelo(nombre, filas, carpeta)
        if nombre == "4x128_relu_BN_DO0.2" and tarea == "todo":
            parcial = carpeta / "ejercicio_7"
            parcial.mkdir(exist_ok=True)
            resumen(grupos, parcial)
            informe(grupos, parcial, args.prueba)
            print("Parte CNN terminada. Ya puedes consultar ejercicio_7/resultados.pdf.", flush=True)
    informe(grupos, destino, args.prueba)
    candidatas = {k: v for k, v in grupos.items() if k.startswith("CNN_")}
    if candidatas and not args.prueba:
        mejor = elegir(candidatas)
        print("Mejor CNN por validación media:", mejor, "| Test medio:", round(media(grupos[mejor], "test"), 2), "%")
        print(error_principal(grupos[mejor]))
    print("Terminado:", destino / "resultados.pdf")


if __name__ == "__main__":
    # Sin argumentos se ejecuta únicamente la tarea final.
    main()

