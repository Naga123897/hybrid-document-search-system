
import inspect
import httpx

from google import genai
from google.genai import errors, types


print("=" * 60)
print("GEMINI SDK INSPECTION")
print("=" * 60)

# 1. SDK version
from importlib.metadata import version

print("\nSDK VERSION:")
print(version("google-genai"))


# 2. Client configuration
print("\nCLIENT SIGNATURE:")
print(inspect.signature(genai.Client))


# 3. HTTP options
print("\nHTTP OPTIONS:")

if hasattr(types, "HttpOptions"):
    print(inspect.signature(types.HttpOptions))
else:
    print("HttpOptions not found")


# 4. Retry-related configuration
print("\nRETRY-RELATED TYPES:")

retry_names = [
    name for name in dir(types)
    if "retry" in name.lower()
]

print(retry_names)


# 5. Gemini API exceptions
print("\nGEMINI API EXCEPTIONS:")

for name in ["APIError", "ClientError", "ServerError"]:
    error_class = getattr(errors, name, None)

    print(f"\n{name}:")
    print(error_class)

    if error_class:
        print("Signature:", inspect.signature(error_class))
        print("Source:", inspect.getsourcefile(error_class))

        try:
            print(inspect.getsource(error_class)[:3500])
        except (OSError, TypeError):
            print("Source unavailable")


# 6. HTTPX exception hierarchy
print("\nHTTPX EXCEPTION HIERARCHY:")

for name in [
    "TimeoutException",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "RequestError"
]:
    exception_class = getattr(httpx, name, None)

    if exception_class:
        print(name, ":", exception_class.__mro__)


# 7. Inspect embed_content
print("\nEMBED CONTENT INSPECTION:")

inspection_client = genai.Client(
    api_key="inspection-only-not-a-real-key"
)

method = inspection_client.models.embed_content

print("Method signature:")
print(inspect.signature(method))

print("Method source:")
print(inspect.getsourcefile(method))


# 8. Inspect embedding response models
print("\nEMBEDDING RESPONSE TYPES:")

for name in dir(types):
    if "EmbedContent" in name or "ContentEmbedding" in name:
        model = getattr(types, name)

        print("\nModel:", name)

        if hasattr(model, "model_fields"):
            print("Fields:", model.model_fields)

        elif hasattr(model, "__annotations__"):
            print("Annotations:", model.__annotations__)


# 9. Inspect internal HTTP configuration
print("\nINTERNAL CLIENT CONFIGURATION:")

api_client = inspection_client._api_client

print("Internal client class:", type(api_client))
print("Internal client attributes:")

for name in dir(api_client):
    if any(word in name.lower() for word in [
        "retry", "http", "option", "timeout"
    ]):
        if not name.startswith("__"):
            try:
                value = getattr(api_client, name)
                print(name, ":", type(value))
            except Exception:
                print(name, ": unavailable")


print("\nINSPECTION COMPLETED")
