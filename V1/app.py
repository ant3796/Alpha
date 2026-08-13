from flask import Flask, request, jsonify
import mysql.connector
from flask_cors import CORS


app = Flask(__name__)
CORS(app)


# Configuración de la base de datos
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="***REMOVED***",  # ← el que pusiste en MySQL
    database="finanzas"
)

print("Conexión OK")

@app.route('/add_transaction', methods=['POST'])
def add_transaction():
    data = request.json

    cursor = db.cursor()

    query = """
        INSERT INTO transactions (user_id, type, amount, category, description, date)
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    values = (
        3,
        data['type'],
        data['amount'],
        data['category'],
        data['description'],
        data['date']
    )

    cursor.execute(query, values)
    db.commit()

    return jsonify({"message": "Transacción añadida"})


@app.route('/transactions/<int:user_id>', methods=['GET'])
def get_transactions(user_id):
    cursor = db.cursor(dictionary=True)

    cursor.execute("""
        SELECT type, amount, category, description, date
        FROM transactions
        WHERE user_id = %s
        ORDER BY date DESC
    """, (user_id,))

    transactions = cursor.fetchall()

    return jsonify(transactions)


# Obtener balance
@app.route('/balance/<int:user_id>', methods=['GET'])
def get_balance(user_id):
    cursor = db.cursor(dictionary=True)

    cursor.execute("SELECT SUM(amount) as total FROM transactions WHERE user_id=%s AND type='income'", (user_id,))
    income = cursor.fetchone()['total'] or 0

    cursor.execute("SELECT SUM(amount) as total FROM transactions WHERE user_id=%s AND type='expense'", (user_id,))
    expense = cursor.fetchone()['total'] or 0

    return jsonify({
        "income": float(income),
        "expense": float(expense),
        "balance": float(income - expense)
    })


if __name__ == '__main__':
    app.run(debug=True)