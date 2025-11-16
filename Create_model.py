import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#----------------- ここから使う変数を定義していくよ
SERIAL_PORT_PATH = 'COM4'#WindowsのLoRa32のPATH.Kakip(Linux)だと/dev/ttyACM0
BAUD_LATE = 115200
DATA_FILE = "sensor_collect_file.csv"
MODEL_TFLITE_OUTPUT = "Kmodel_data.tffile"
MODEL_HEADER_OUTPUT = "Kmodel_data.h"
MODEL_CC_OUTPUT = "Kmodel_data.cc"
ACTIVE_CSV_LENGTH = 100
UPDATE_NUMBER = 20
CSV_DELIMITER = ','
DATA_HEADERS = ["CH0", "CH1", "Normal", "Temperature", "Humidity", "Gain", "Wave"]

df = pd.read_csv(DATA_FILE, sep=',', encoding='utf-8')

X_df = df.drop('Wave', axis=1)
y_df = df['Wave']

unique_wavelengths = sorted(y_df.unique())#ラベルを並べる
WAVELENGTH_TO_ID = {}
for i, wl in enumerate(unique_wavelengths):#enumerate = 引数のインデックスを取得する
  WAVELENGTH_TO_ID[wl] = i

  ID_TO_WAVELENGTH = {}
  for wl, i in WAVELENGTH_TO_ID.items():
      ID_TO_WAVELENGTH[i] = wl

  NUM_CLASSES = len(unique_wavelengths) # クラス数 (例: 20)

  X_train, X_test, y_train, y_test = train_test_split(X_df, y_df, test_size=0.2, random_state=42, stratify=y_df, shuffle=True)
  scaler = StandardScaler()
  x_train = X_train.values
  x_test  = X_test.values

  std_x_train = scaler.fit_transform(x_train)
  std_x_test  = scaler.transform(x_test)

  # ラベルを整数IDに変換
  y_train_id = y_train.map(WAVELENGTH_TO_ID).values
  y_test_id = y_test.map(WAVELENGTH_TO_ID).values

  #ラベルのonehotベクトル化([0,0,0,0,0,1,0]みたくして有限個のラベルの種類をわかりやすくする)(onehot化)
  class_num = NUM_CLASSES
  y_train = tf.keras.utils.to_categorical(y_train_id, class_num)
  y_test  = tf.keras.utils.to_categorical(y_test_id, class_num)

  # XをNumPy配列に変換し、CNNが要求する3次元 (サンプル数, 時系列長, 1) に整形
  #Xを32bitのfloat形に整形
  X_train_np = X_train.values.astype(np.float32)
  X_test_np = X_test.values.astype(np.float32)

  # 最後の次元を追加 (チャンネル数=1)
  #ちなみに・・・x_trainおよびx_testはサンプル数(用意したデータの数)、時系列長(各サンプルのデータの長さ)、チャンネル数(CSVは一次元だから１で固定)の３チャネルある
  X_train_reshaped = X_train_np[..., np.newaxis]
  X_test_reshaped = X_test_np[..., np.newaxis]

  INPUT_SHAPE = X_train_reshaped.shape[1:]#[1:]

  model = tf.keras.models.Sequential([
    # 入力層
    tf.keras.layers.Input(shape=INPUT_SHAPE),
        
    # --- [特徴抽出ブロック 1] ---
    # Conv1Dは時間軸(シーケンス長)に対してフィルタをかける
    tf.keras.layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same'),
    tf.keras.layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling1D(pool_size=2), 
    tf.keras.layers.BatchNormalization(), 
        
    # --- [特徴抽出ブロック 2] ---
    tf.keras.layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
    tf.keras.layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling1D(pool_size=2), 
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
        
    # --- [分類ヘッド] ---
    # GlobalPoolingで、残った時間軸の特徴を平均化して1次元に凝縮
    tf.keras.layers.GlobalAveragePooling1D(),
        
    # 全結合層
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
        
    # 最終的なSoftmax層
    tf.keras.layers.Dense(class_num, activation='softmax')
  ])

  # モデルのコンパイル
  model.compile(
      optimizer='adam',#最適化関数=Adam
      loss='categorical_crossentropy', #損失関数=クロスエントロピー
      metrics=['accuracy']
  )

  model.summary()#モデルの詳細

  #訓練の設定
  model.fit(
      X_train_reshaped,
      y_train,
      epochs=500,
      batch_size=32,
      validation_data=(X_test_reshaped, y_test)
  )

  # モデルの評価 (損失と精度を取得)
  loss, accuracy = model.evaluate(X_test_reshaped, y_test, verbose=0)

  print(f"\n--- 訓練完了 ---")
  print(f"--- テストデータでの最終的な精度: {accuracy:.4f} ---")


  # テストデータに対するSoftmaxの出力確率を取得
  y_pred_probs = model.predict(X_test_reshaped)
  print(y_pred_probs)