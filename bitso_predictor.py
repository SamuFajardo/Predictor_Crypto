
# --- BITSO PREDICTOR REAL AUTOMATIZADO ---
# Samuel | Adaptado para operar en pesos argentinos (ARS)

import time
import hmac
import hashlib
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import requests
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import os

# --- CREDENCIALES BITSO ---
BITSO_API_KEY = "colcar claves"
BITSO_API_SECRET = "colocar claves"

# --- CONFIGURACIÓN ---
ARG_TZ = ZoneInfo("America/Argentina/Buenos_Aires")
MAILJET_SECRET_KEY = 'colocar claves'
MAILJET_API_KEY = 'colocar claves'
FROM_EMAIL = 'mail para recibir '
TO_EMAIL = 'mailpara recibir'

# Libros en ARS confirmados
BITSO_BOOKS = [
    "btc_ars", "eth_ars", "usdt_ars", "usd_ars", "dai_ars"
]

WINDOW = 14
MONTO_OPERACION_ARS = 1000  # Monto por operación en ARS

def firmar(endpoint, metodo="GET", cuerpo=""):
    nonce = str(int(time.time() * 1000))
    mensaje = nonce + metodo + endpoint + cuerpo
    firma = hmac.new(BITSO_API_SECRET.encode(), mensaje.encode(), hashlib.sha256).hexdigest()
    headers = {
        "Authorization": f"Bitso {BITSO_API_KEY}:{nonce}:{firma}",
        "Content-Type": "application/json"
    }
    return headers

def saldo_ars():
    print("🔎 Consultando saldo en ARS...")
    url = "https://api.bitso.com/v3/balance/"
    headers = firmar("/v3/balance/")
    r = requests.get(url, headers=headers)
    data = r.json()
    for b in data["payload"]["balances"]:
        if b["currency"] == "ars":
            return float(b["available"])
    return 0

def comprar(book, monto_ars):
    body = json.dumps({
        "book": book,
        "side": "buy",
        "type": "market",
        "minor": f"{monto_ars:.2f}"
    })
    headers = firmar("/v3/orders/", metodo="POST", cuerpo=body)
    r = requests.post("https://api.bitso.com/v3/orders/", data=body, headers=headers)
    return r.json()

def vender(book, cantidad):
    body = json.dumps({
        "book": book,
        "side": "sell",
        "type": "market",
        "major": f"{cantidad:.8f}"
    })
    headers = firmar("/v3/orders/", metodo="POST", cuerpo=body)
    r = requests.post("https://api.bitso.com/v3/orders/", data=body, headers=headers)
    return r.json()

def balance_criptos():
    print("📦 Consultando balances de criptos...")
    url = "https://api.bitso.com/v3/balance/"
    headers = firmar("/v3/balance/")
    r = requests.get(url, headers=headers)
    data = r.json()
    balances = {}
    for b in data["payload"]["balances"]:
        if float(b["available"]) > 0 and b["currency"] not in ["ars"]:
            balances[b["currency"]] = float(b["available"])
    return balances

def get_prices(book):
    try:
        url = f"https://api.bitso.com/v3/trades/?book={book}&limit=200"
        response = requests.get(url, timeout=10)
        if response.status_code != 200:
            return None
        df = pd.DataFrame(response.json().get("payload", []))
        df["price"] = df["price"].astype(float)
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True).dt.tz_convert(ARG_TZ)
        return df.sort_values("created_at").reset_index(drop=True)
    except:
        return None

def add_indicators(df):
    if df is None or len(df) < 30: return None
    df["delta"] = df["price"].diff()
    df["gain"] = df["delta"].clip(lower=0)
    df["loss"] = -df["delta"].clip(upper=0)
    df["avg_gain"] = df["gain"].rolling(WINDOW).mean()
    df["avg_loss"] = df["loss"].rolling(WINDOW).mean()
    df["RS"] = df["avg_gain"] / df["avg_loss"]
    df["RSI"] = 100 - (100 / (1 + df["RS"]))
    df["EMA12"] = df["price"].ewm(span=12).mean()
    df["EMA26"] = df["price"].ewm(span=26).mean()
    df["MACD"] = df["EMA12"] - df["EMA26"]
    return df.dropna()

def prepare_data():
    X, y = [], []
    for book in BITSO_BOOKS:
        df = add_indicators(get_prices(book))
        if df is None: continue
        for i in range(len(df) - 2):
            feat = df[["RSI", "MACD"]].iloc[i].values
            target = int(df["price"].iloc[i+2] > df["price"].iloc[i])
            X.append(feat)
            y.append(target)
    if not X: return pd.DataFrame(), pd.Series()
    return pd.DataFrame(X, columns=["RSI", "MACD"]), pd.Series(y)

def train_model():
    X, y = prepare_data()
    if X.empty:
        print("⚠️ Datos insuficientes para entrenar.")
        return None
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train = X_train.astype("float32")  # Fix de compatibilidad
    model = XGBClassifier(eval_metric="logloss")
    model.fit(X_train, y_train)
    return model

def send_email(subject, body):
    print("📧 Enviando email...")
    try:
        requests.post("https://api.mailjet.com/v3.1/send",
            auth=(MAILJET_API_KEY, MAILJET_SECRET_KEY),
            json={"Messages":[{
                "From": {"Email": FROM_EMAIL, "Name": "Bot Cripto"},
                "To": [{"Email": TO_EMAIL}],
                "Subject": subject,
                "TextPart": body
            }]})
    except Exception as e:
        print("Email error:", e)

def main():
    print("🔄 Entrenando modelo...")
    model = train_model()
    if model is None:
        send_email("Error Cripto", "❌ No se pudo entrenar el modelo.")
        return
    print("✅ Modelo entrenado con éxito.")

    saldo = saldo_ars()
    print(f"💰 Saldo ARS: ${saldo:.2f}")
    compras, ventas = [], []

    print("🔍 Analizando oportunidades de compra...")
    oportunidades = []
    for book in BITSO_BOOKS:
        df = add_indicators(get_prices(book))
        if df is None:
            print(f"⚠️ Sin datos en {book}")
            continue
        feat = df[["RSI", "MACD"]].iloc[-1].values.reshape(1, -1)
        prob = model.predict_proba(feat)[0][1]
        precio = df["price"].iloc[-1]
        rsi = df["RSI"].iloc[-1]
        oportunidades.append((prob, book, precio, rsi))
        print(f"📊 {book}: subida {prob*100:.1f}%, RSI {rsi:.1f}")

    oportunidades.sort(reverse=True)

    for prob, book, precio, rsi in oportunidades[:3]:
        if saldo >= MONTO_OPERACION_ARS:
            print(f"🟢 Comprando {book}...")
            r = comprar(book, MONTO_OPERACION_ARS)
            compras.append((book, MONTO_OPERACION_ARS, prob * 100, rsi))
            saldo -= MONTO_OPERACION_ARS

    print("📤 Evaluando ventas...")
    bals = balance_criptos()
    for currency, cantidad in bals.items():
        book = f"{currency}_ars"
        df = add_indicators(get_prices(book))
        if df is None: continue
        rsi = df["RSI"].iloc[-1]
        max24 = df[df["created_at"] > datetime.now(ARG_TZ) - timedelta(hours=24)]["price"].max()
        actual = df["price"].iloc[-1]
        motivo = None
        if rsi > 70:
            motivo = f"RSI alto: {rsi:.1f}"
        elif actual < max24 * 0.97:
            motivo = "Caída > 3%"
        if motivo:
            print(f"🔴 Vendiendo {currency}: {motivo}")
            r = vender(book, cantidad)
            ventas.append((currency, actual, motivo))

    mensaje = "📊 RESUMEN DE MERCADO:
"
    for prob, book, precio, rsi in oportunidades:
        mensaje += f"📊 {book}: subida {prob*100:.1f}%, RSI {rsi:.1f}
"
    mensaje += "
"

    if compras:
        mensaje += "🛒 COMPRAS:
"
        for c in compras:
            mensaje += f"- {c[0].upper()}: ${c[1]:.2f} ARS, subida: {c[2]:.1f}%, RSI: {c[3]:.1f}
"

    if ventas:
        mensaje += "📉 VENTAS:
"
        for v in ventas:
            mensaje += f"- {v[0].upper()}: vendido a ${v[1]:.2f} ARS ({v[2]})
"

    if not compras and not ventas:
        mensaje += "⏳ No hubo compras ni ventas. El sistema sigue monitoreando.
"

    mensaje += f"\n💵 Saldo ARS real: ${saldo:.2f}"

    send_email("📊 Reporte Cripto - Bot Real (ARS)", mensaje)
    print("✅ Proceso completado.")

# --- INICIO ---
if __name__ == "__main__":
    print("🚀 Iniciando bot cripto (ARS)...")
    main()