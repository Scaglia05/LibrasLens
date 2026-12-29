"""Treina o MLP e salva o modelo com suas classes e métricas em uma pasta própria.

matplotlib e tensorflow são importados dentro da função: assim a falta dos
dados é avisada (e testada) sem as dependências pesadas.
"""
import datetime
import json
from pathlib import Path

import numpy as np

# Caminhos partem da raiz do projeto, para o script funcionar de qualquer pasta
RAIZ = Path(__file__).resolve().parent.parent
DIR_PRONTOS = RAIZ / "data_ready"
DIR_MODELOS = RAIZ / "models"

SEMENTE = 42
# Fração do rótulo real previsto como outro acima da qual o par é apontado
CORTE_CONFUSAO = 0.01


def analisar_confusao(y_real, y_previsto, classes, corte=CORTE_CONFUSAO):
    """Matriz de confusão e pares (real, previsto) acima do corte, em tipos do JSON.

    A acurácia geral esconde um par ruim: uma pose nova parecida com uma letra
    pode errar quase sempre e ainda assim pesar pouco na média.
    """
    n = len(classes)
    matriz = np.zeros((n, n), dtype=np.int64)
    np.add.at(matriz, (np.asarray(y_real), np.asarray(y_previsto)), 1)
    suporte = matriz.sum(axis=1)
    pares = []
    for i in range(n):
        for j in range(n):
            # Classe sem amostra no teste não tem taxa; fica fora em vez de dividir por zero
            if i != j and suporte[i] and matriz[i, j] / suporte[i] > corte:
                pares.append({
                    "real": classes[i], "previsto": classes[j],
                    "taxa": float(matriz[i, j] / suporte[i]),
                    "amostras": int(matriz[i, j]), "teste_da_classe": int(suporte[i]),
                })
    pares.sort(key=lambda p: -p["taxa"])
    return {
        "classes": list(classes),
        "matriz": matriz.tolist(),
        "teste_por_classe": {c: int(suporte[i]) for i, c in enumerate(classes)},
        "corte": corte,
        "pares": pares,
    }


def treinar_modelo_mlp(dir_prontos=DIR_PRONTOS, dir_modelos=DIR_MODELOS):
    """Devolve a pasta do modelo salvo, ou None se não houver dados preparados."""
    inicio = datetime.datetime.now()
    print(f"🚀 Iniciando Treinamento de Landmarks - {inicio}")

    # 1. CARREGAR DADOS PRÉ-PROCESSADOS
    dir_prontos = Path(dir_prontos)
    try:
        X_train, y_train, X_val, y_val, X_test, y_test = (
            np.load(dir_prontos / f"{eixo}_{conjunto}.npy")
            for conjunto in ("train", "val", "test")
            for eixo in ("X", "y")
        )
        classes = json.loads((dir_prontos / "classes.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        print("❌ Erro: Arquivos em 'data_ready/' não encontrados. Rode o pré-processamento primeiro.")
        return None

    import matplotlib.pyplot as plt
    from tensorflow import keras
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    # Antes de criar as camadas: fixa pesos iniciais, dropout e ordem das amostras
    keras.utils.set_random_seed(SEMENTE)

    # 2. ARQUITETURA MLP (Multi-Layer Perceptron)
    # Ideal para processar coordenadas geométricas
    model = Sequential([
        # Camada de entrada: 63 neurônios (21 pontos x 3 coordenadas)
        Dense(128, activation='relu', input_shape=(63,)),
        BatchNormalization(), # Normaliza os pesos para treino mais rápido
        Dropout(0.2),

        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),

        Dense(32, activation='relu'),

        # Camada de saída: Uma probabilidade para cada classe
        Dense(len(classes), activation='softmax')
    ])

    # 3. COMPILAÇÃO
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy', # Usamos sparse pois o y é inteiro
        metrics=['accuracy']
    )

    # 4. CALLBACKS ACADÊMICOS
    # Early stop para evitar overfitting
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    # Reduz o aprendizado se o modelo estagnar (Técnica avançada de IA II)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)

    # 5. EXECUÇÃO
    # O teste fica fora: quem decide quando parar é a validação
    print("[INFO] Treinando a rede de geometria...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100, # Pontos permitem mais épocas pois são leves
        batch_size=32,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )

    # Medidas com os pesos que serão salvos (os da melhor época)
    perda_val, acuracia_val = model.evaluate(X_val, y_val, verbose=0)
    perda_teste, acuracia_teste = model.evaluate(X_test, y_test, verbose=0)

    # Confusão no teste: mostra quais classes se misturam, que a média não mostra
    previstos = np.argmax(model.predict(X_test, verbose=0), axis=1)
    confusao = analisar_confusao(y_test, previstos, classes)

    # 6. SALVAMENTO
    # Modelo e classes na mesma pasta, para o app nunca combinar um par errado.
    # mkdir sem exist_ok: um treino nunca sobrescreve outro
    pasta = Path(dir_modelos) / f"{datetime.datetime.now():%Y%m%d-%H%M%S}"
    pasta.mkdir(parents=True)
    model.save(str(pasta / "modelo.h5"))
    (pasta / "classes.json").write_text(json.dumps(classes), encoding="utf-8")
    metricas = {
        "semente": SEMENTE,
        "amostras": {"treino": len(y_train), "validacao": len(y_val), "teste": len(y_test)},
        "epocas": len(history.history["loss"]),
        "validacao": {"perda": float(perda_val), "acuracia": float(acuracia_val)},
        "teste": {"perda": float(perda_teste), "acuracia": float(acuracia_teste)},
        "confusao": confusao,
    }
    (pasta / "metricas.json").write_text(json.dumps(metricas, indent=2), encoding="utf-8")

    print(f"✅ Modelo de Landmarks salvo em: {pasta}")
    print(f"📊 Validação: acurácia {acuracia_val:.4f} | perda {perda_val:.4f}")
    print(f"📊 Teste: acurácia {acuracia_teste:.4f} | perda {perda_teste:.4f}")
    for par in confusao["pares"]:
        print(
            f"⚠️ Confusão: {par['real']} previsto como {par['previsto']} em {par['taxa']:.1%} "
            f"({par['amostras']} de {par['teste_da_classe']} amostras de teste)."
        )
    if confusao["pares"]:
        print("   Teste pequeno por classe exagera ou esconde confusão; veja 'teste_por_classe' em metricas.json.")
    print("⚠️ O teste vem das mesmas sessões do treino: não mede outra pessoa.")

    # 7. GRÁFICOS DE PERFORMANCE (Essencial para o Artigo)
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Treino')
    plt.plot(history.history['val_accuracy'], label='Validação')
    plt.title('Acurácia por Época')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Treino')
    plt.plot(history.history['val_loss'], label='Validação')
    plt.title('Perda (Loss) por Época')
    plt.legend()

    plt.show()
    return pasta

if __name__ == "__main__":
    treinar_modelo_mlp()
