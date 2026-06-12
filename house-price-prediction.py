from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

app = FastAPI()

data = {
    "area": [1000, 1200, 1500, 1800, 2000],
    "bedrooms": [2, 2, 3, 3, 4],
    "price": [3000000, 3500000, 5000000, 6000000, 7000000]
}

df = pd.DataFrame(data)

x = df[["area", "bedrooms"]]
y = df["price"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor()

model.fit(
    x_train,
    y_train
)


class House(BaseModel):
    area: int
    bedrooms: int


@app.post("/predict")
def predict(house: House):

    result = model.predict(
        [[house.area, house.bedrooms]]
    )

    return {
        "predicted_price": float(result[0])
    }