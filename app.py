import random
import json
import os
import pandas as pd
from flask import Flask, render_template, request, session, redirect, url_for, flash
from recommendation import generate_recommendations, generate_all_recommendations
from functools import wraps
from datetime import datetime

app = Flask(__name__)
app.secret_key = "grocery_secret_key"

ORDERS_FILE = "orders.json"

def load_orders():
    try:
        if os.path.exists(ORDERS_FILE):
            with open(ORDERS_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                return data if isinstance(data, list) else []
    except Exception:
        pass
    return []

def save_orders(orders_list):
    with open(ORDERS_FILE, "w", encoding="utf-8") as fh:
        json.dump(orders_list, fh, indent=2)

# ── Credentials ───────────────────────────────────────────
USERS = {
    "customer": {"password": "1234",     "role": "customer"},
    "rutuja":   {"password": "1234",     "role": "customer"},
    "admin":    {"password": "admin123", "role": "admin"},
}

# ── Product Prices ────────────────────────────────────────
PRICES = {
    "Rice": 60, "Wheat": 45, "Flour": 40, "Bread": 35,
    "Pasta": 55, "Noodles": 30, "Beans": 80, "Lentils": 90,
    "Chickpeas": 75, "Peanuts": 50, "Milk": 25, "Butter": 55,
    "Cheese": 120, "Yogurt": 40, "Eggs": 70, "Apples": 150,
    "Bananas": 40, "Tomatoes": 30, "Corn": 20, "Potatoes": 25,
    "Onions": 20, "Garlic": 35, "Ginger": 30, "Coffee": 200,
    "Tea": 110, "Spices": 60, "Salt": 15, "Sugar": 45,
    "Cooking Oil": 130, "Biscuits": 30,
}

# ── Stock Levels (units available) ───────────────────────
STOCK = {
    "Rice": 50, "Wheat": 30, "Flour": 25, "Bread": 40,
    "Pasta": 35, "Noodles": 60, "Beans": 20, "Lentils": 15,
    "Chickpeas": 18, "Peanuts": 45, "Milk": 8, "Butter": 12,
    "Cheese": 10, "Yogurt": 22, "Eggs": 5, "Apples": 3,
    "Bananas": 55, "Tomatoes": 70, "Corn": 80, "Potatoes": 65,
    "Onions": 90, "Garlic": 40, "Ginger": 35, "Coffee": 28,
    "Tea": 33, "Spices": 42, "Salt": 100, "Sugar": 75,
    "Cooking Oil": 7, "Biscuits": 50,
}

# ── In-memory store for customer carts & orders ──────────
CUSTOMER_CARTS  = {}          # { username: [items] }
ORDERS          = load_orders()  # persisted to orders.json

# ── Auth helpers ──────────────────────────────────────────
def login_required(role=None):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if "user" not in session:
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                return redirect(url_for("login"))
            return f(*args, **kwargs)
        return wrapper
    return decorator

# ── Helpers ───────────────────────────────────────────────
def get_all_items():
    df = pd.read_csv("dataset.csv").dropna()
    items = set()
    for row in df["Items"]:
        for item in str(row).replace('"', '').split(","):
            items.add(item.strip())
    return sorted(items)

def cart_total(cart):
    # cart is now a dict {item: qty}
    if isinstance(cart, list):
        return sum(PRICES.get(item, 0) for item in cart)
    return sum(PRICES.get(item, 0) * qty for item, qty in cart.items())

def ensure_dict_cart(cart):
    """Convert old list cart to dict format."""
    if isinstance(cart, list):
        return {item: 1 for item in cart}
    return cart if isinstance(cart, dict) else {}

def stock_status(qty):
    if qty <= 5:   return "critical"
    if qty <= 15:  return "low"
    return "ok"

def get_admin_data():
    df = pd.read_csv("dataset.csv").dropna()
    all_items = []
    transactions = []
    for row in df["Items"]:
        clean = str(row).replace('"', '')
        items = [i.strip() for i in clean.split(",") if i.strip()]
        all_items.extend(items)
        transactions.append(", ".join(items))
    freq = pd.Series(all_items).value_counts()
    top_products = [(str(item), int(count)) for item, count in list(freq.head(10).items())]

    # Stock info
    stock_data = []
    for item, qty in sorted(STOCK.items(), key=lambda x: x[1]):
        stock_data.append({
            "name":   item,
            "qty":    qty,
            "price":  PRICES.get(item, 0),
            "status": stock_status(qty),
        })

    # Customer cart data
    customer_data = []
    for username, cart in CUSTOMER_CARTS.items():
        cart = ensure_dict_cart(cart)
        if cart:
            customer_data.append({
                "username": username,
                "items":    list(cart.keys()),
                "total":    cart_total(cart),
                "count":    sum(cart.values()),
            })

    # Monthly stats from orders
    from collections import defaultdict
    monthly = defaultdict(lambda: {"orders": 0, "revenue": 0})
    for o in ORDERS:
        try:
            month = datetime.strptime(o["time"], "%d %b %Y, %I:%M %p").strftime("%b %Y")
        except Exception:
            month = "Unknown"
        monthly[month]["orders"]  += 1
        monthly[month]["revenue"] += o["total"]

    monthly_stats = [
        {"month": m, "orders": v["orders"], "revenue": int(v["revenue"])}
        for m, v in sorted(
            monthly.items(),
            key=lambda x: datetime.strptime(x[0], "%b %Y") if x[0] != "Unknown" else datetime.min,
            reverse=True)
    ][:6]

    return {
        "total_transactions": len(df),
        "total_products":     len(PRICES),
        "top_item":           str(freq.idxmax()),
        "top_products":       top_products,
        "recent_transactions":transactions[-10:][::-1],
        "stock_data":         stock_data,
        "customer_carts":     customer_data,
        "orders":             ORDERS[-10:][::-1],
        "total_orders":       len(ORDERS),
        "low_stock_count":    sum(1 for q in STOCK.values() if q <= 15),
        "active_carts":       len([c for c in CUSTOMER_CARTS.values() if c]),
        "monthly_stats":      monthly_stats,
        "total_revenue":      int(sum(o["total"] for o in ORDERS)),
    }

# ── Routes ────────────────────────────────────────────────

@app.route("/")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    return redirect(url_for("home"))


@app.route("/login", methods=["GET", "POST"])
def login():
    role  = request.args.get("role", "customer")
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        role     = request.form.get("role", "customer")
        user     = USERS.get(username)
        if user and user["password"] == password and user["role"] == role:
            session["user"] = username
            session["role"] = role
            session["cart"] = CUSTOMER_CARTS.get(username, {})
            return redirect(url_for("admin_dashboard") if role == "admin" else url_for("home"))
        error = "Invalid username or password."
    return render_template("login.html", role=role, error=error)


@app.route("/logout")
def logout():
    # Save cart before logout
    user = session.get("user")
    if user:
        CUSTOMER_CARTS[user] = session.get("cart", {})
    session.clear()
    return redirect(url_for("login"))


# ── Customer routes ───────────────────────────────────────

@app.route("/shop")
@login_required(role="customer")
def home():
    cart  = ensure_dict_cart(session.get("cart", {}))
    session["cart"] = cart
    total = cart_total(cart)
    CUSTOMER_CARTS[session["user"]] = cart
    return render_template("index.html", products=get_all_items(),
                           cart=cart, prices=PRICES, total=total, stock=STOCK)


@app.route("/add", methods=["POST"])
@login_required(role="customer")
def add():
    item = request.form.get("product")
    qty  = int(request.form.get("qty", 1))
    cart = ensure_dict_cart(session.get("cart", {}))
    if item:
        cart[item] = cart.get(item, 0) + qty
    session["cart"] = cart
    CUSTOMER_CARTS[session["user"]] = cart
    return redirect(url_for("home"))


@app.route("/update-qty", methods=["POST"])
@login_required(role="customer")
def update_qty():
    item = request.form.get("item")
    qty  = int(request.form.get("qty", 1))
    cart = ensure_dict_cart(session.get("cart", {}))
    if item in cart:
        if qty <= 0:
            del cart[item]
        else:
            cart[item] = qty
    session["cart"] = cart
    CUSTOMER_CARTS[session["user"]] = cart
    return redirect(url_for("home"))


@app.route("/remove", methods=["POST"])
@login_required(role="customer")
def remove():
    item = request.form.get("item")
    cart = ensure_dict_cart(session.get("cart", {}))
    if item in cart:
        del cart[item]
    session["cart"] = cart
    CUSTOMER_CARTS[session["user"]] = cart
    return redirect(url_for("home"))


@app.route("/clear", methods=["POST"])
@login_required(role="customer")
def clear():
    session["cart"] = {}
    CUSTOMER_CARTS[session["user"]] = {}
    return redirect(url_for("home"))


@app.route("/recommend")
@login_required(role="customer")
def recommend():
    cart       = ensure_dict_cart(session.get("cart", {}))
    cart_items = list(cart.keys())
    all_rec = generate_all_recommendations(cart_items) if cart_items else {}
    seen = []
    for method_items in all_rec.values():
        for item in method_items:
            if item not in seen and item not in cart_items:
                seen.append(item)
    return render_template("recommendations.html",
                           cart=cart, prices=PRICES,
                           all_rec=all_rec,
                           top_picks=seen[:5])


@app.route("/cart")
@login_required(role="customer")
def view_cart():
    cart        = ensure_dict_cart(session.get("cart", {}))
    total       = cart_total(cart)
    tax         = round(total * 0.05)

    # Discount tiers based on subtotal
    if total >= 1000:
        discount_pct = 50
        discount_label = "50% OFF (₹1000+ order)"
    elif total >= 700:
        discount_pct = 40
        discount_label = "40% OFF (₹700+ order)"
    elif total >= 500:
        discount_pct = 35
        discount_label = "35% OFF (₹500+ order)"
    elif total >= 300:
        discount_pct = 30
        discount_label = "30% OFF (₹300+ order)"
    else:
        discount_pct = 0
        discount_label = None

    discount_amt = round(total * discount_pct / 100)
    discounted_total = total - discount_amt
    grand_total = discounted_total + tax

    cart_items  = list(cart.keys())
    suggestions = generate_recommendations(cart_items) if cart_items else []
    return render_template("cart.html", cart=cart, prices=PRICES,
                           total=total, tax=tax, grand_total=grand_total,
                           discount_pct=discount_pct, discount_amt=discount_amt,
                           discount_label=discount_label,
                           suggestions=suggestions)


@app.route("/checkout")
@login_required(role="customer")
def checkout():
    cart = ensure_dict_cart(session.get("cart", {}))
    if not cart:
        return redirect(url_for("home"))
    total = cart_total(cart)

    if total >= 1000:
        discount_pct = 50
    elif total >= 700:
        discount_pct = 40
    elif total >= 500:
        discount_pct = 35
    elif total >= 300:
        discount_pct = 30
    else:
        discount_pct = 0

    discount_amt     = round(total * discount_pct / 100)
    discounted_total = total - discount_amt
    tax              = round(discounted_total * 0.05)
    grand_total      = discounted_total + tax
    return render_template("checkout.html", cart=cart, prices=PRICES,
                           total=total, tax=tax, grand_total=grand_total,
                           discount_pct=discount_pct, discount_amt=discount_amt)


@app.route("/place-order", methods=["POST"])
@login_required(role="customer")
def place_order():
    cart = ensure_dict_cart(session.get("cart", {}))
    payment_map = {
        "credit_card": "Credit / Debit Card",
        "paypal":      "PayPal",
        "cash":        "Cash on Delivery",
        "apple_pay":   "PhonePe",
    }
    total       = cart_total(cart)
    tax         = round(total * 0.05)
    grand_total = total + tax
    payment     = payment_map.get(request.form.get("payment"), "Card")
    order_id    = random.randint(100000, 999999)
    item_count  = sum(cart.values())

    ORDERS.append({
        "order_id":   order_id,
        "customer":   session["user"],
        "items":      [f"{item} x{qty}" for item, qty in cart.items()],
        "total":      grand_total,
        "payment":    payment,
        "time":       datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "status":     "Confirmed",
    })
    save_orders(ORDERS)

    for item, qty in cart.items():
        if item in STOCK:
            STOCK[item] = max(0, STOCK[item] - qty)

    session["cart"] = {}
    CUSTOMER_CARTS[session["user"]] = {}

    return render_template("order_success.html", order_id=order_id,
                           payment=payment, item_count=item_count,
                           grand_total=grand_total)


# ── Admin routes ──────────────────────────────────────────

@app.route("/orders")
@login_required(role="customer")
def order_history():
    all_orders = load_orders()
    current_user = session.get("user", "")
    user_orders = [o for o in all_orders if str(o.get("customer", "")).strip() == str(current_user).strip()]
    user_orders = list(reversed(user_orders))
    return render_template("order_history.html", orders=user_orders, username=current_user)


@app.route("/admin")
@login_required(role="admin")
def admin_dashboard():
    return render_template("admin.html", **get_admin_data())


@app.route("/admin/restock", methods=["POST"])
@login_required(role="admin")
def restock():
    item = request.form.get("item")
    qty  = int(request.form.get("qty", 50))
    if item in STOCK:
        STOCK[item] += qty
    return redirect(url_for("admin_dashboard") + "#stock")


if __name__ == "__main__":
    app.run(debug=True)
