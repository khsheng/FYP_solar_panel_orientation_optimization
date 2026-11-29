import himawari_api

print("Available levels:")
print(himawari_api.available_product_levels())

print("\nAvailable L2 products:")
print(himawari_api.available_products("L2"))