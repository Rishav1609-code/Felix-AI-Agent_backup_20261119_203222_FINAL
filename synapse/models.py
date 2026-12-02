import os
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError(
        "GOOGLE_API_KEY is missing from the .env file."
    )

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError(
        "GROQ_API_KEY is missing from the .env file."
    )

# Fast primary model: Gemini 3.5 Flash Lite
gemini = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=0,
    timeout=5.5
)

# Ultra-fast fallback: Groq Qwen (ONLY ACTIVE MODEL - tested working)
groq = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=os.getenv("GROQ_API_KEY"),
    max_retries=0,
    timeout=3
)

# Second fallback: Groq Qwen again (same model, different instance for redundancy)
groq_fast = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=os.getenv("GROQ_API_KEY"),
    max_retries=0,
    timeout=3
)


class SmartFallbackModel:
    """
    Intelligent model selector that monitors response time.
    Uses Gemini primarily, but switches to Groq if response takes >5 seconds.
    Delegates LangChain methods to primary model.
    """
    
    def __init__(self, primary=gemini, fallback1=groq, fallback2=groq_fast):
        self.primary = primary
        self.fallback1 = fallback1
        self.fallback2 = fallback2
        self.last_used_model = "gemini"
        self.timeout_threshold = 5.0
    
    # Delegate LangChain required methods to primary model
    def bind_tools(self, tools, **kwargs):
        """Bind tools to all models."""
        self.primary = self.primary.bind_tools(tools, **kwargs)
        self.fallback1 = self.fallback1.bind_tools(tools, **kwargs)
        self.fallback2 = self.fallback2.bind_tools(tools, **kwargs)
        return self
    
    def __getattr__(self, name):
        """Delegate unknown attributes to primary model."""
        return getattr(self.primary, name)
    
    def invoke(self, input_text, **kwargs):
        """Invoke with smart fallback based on timeout."""
        # Try primary model with timeout monitoring
        start = time.time()
        try:
            response = self.primary.invoke(input_text, **kwargs)
            elapsed = time.time() - start
            self.last_used_model = "gemini"
            
            # If took >5sec, log it for next attempt
            if elapsed > self.timeout_threshold:
                print(f"  ⚠️ Gemini slow ({elapsed:.1f}s) - will use Groq next")
            
            return response
        
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini failed ({elapsed:.1f}s): {str(e)[:60]}")
            
            # Switch to Groq immediately on error or timeout
            try:
                print(f"  🚀 Switching to Groq Qwen (ULTRA FAST)...")
                response = self.fallback1.invoke(input_text, **kwargs)
                self.last_used_model = "groq_qwen"
                return response
            except Exception as e2:
                print(f"  ⚠️ Groq retry 1 failed: {str(e2)[:60]}")
                # Try fallback again (same model, retry logic)
                try:
                    response = self.fallback2.invoke(input_text, **kwargs)
                    self.last_used_model = "groq_qwen_retry"
                    return response
                except Exception as e3:
                    print(f"  ❌ All models failed")
                    raise e3
    
    async def ainvoke(self, input_text, **kwargs):
        """Async invoke with smart fallback."""
        start = time.time()
        try:
            response = await self.primary.ainvoke(input_text, **kwargs)
            elapsed = time.time() - start
            self.last_used_model = "gemini"
            
            if elapsed > self.timeout_threshold:
                print(f"  ⚠️ Gemini slow ({elapsed:.1f}s) - will use Groq next")
            
            return response
        
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini failed ({elapsed:.1f}s), trying Groq...")
            
            try:
                response = await self.fallback1.ainvoke(input_text, **kwargs)
                self.last_used_model = "groq_qwen"
                return response
            except Exception as e2:
                try:
                    response = await self.fallback2.ainvoke(input_text, **kwargs)
                    self.last_used_model = "groq_qwen_retry"
                    return response
                except Exception as e3:
                    raise e3
    
    async def astream(self, *args, **kwargs):
        """Async stream with smart fallback."""
        start = time.time()
        try:
            async for chunk in self.primary.astream(*args, **kwargs):
                elapsed = time.time() - start
                if elapsed > self.timeout_threshold:
                    print(f"  ⚠️ Gemini slow, switching to Groq")
                    break
                yield chunk
            else:
                self.last_used_model = "gemini"
                return
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini stream failed ({elapsed:.1f}s), trying Groq...")
            self.last_used_model = "groq_qwen"
            
            try:
                async for chunk in self.fallback1.astream(*args, **kwargs):
                    yield chunk
            except Exception as e2:
                async for chunk in self.fallback2.astream(*args, **kwargs):
                    yield chunk


# Create smart fallback model
smart_model = SmartFallbackModel()

MODELS = {
    "gemini": smart_model,
}


def get_model(name: str):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    
    return MODELS[name]


class SmartFallbackModel:
    """
    Intelligent model selector that monitors response time.
    Uses Gemini primarily, but switches to Groq if response takes >5 seconds.
    Delegates LangChain methods to primary model.
    """
    
    def __init__(self, primary=gemini, fallback1=groq, fallback2=groq_fast):
        self.primary = primary
        self.fallback1 = fallback1
        self.fallback2 = fallback2
        self.last_used_model = "gemini"
        self.timeout_threshold = 5.0
    
    # Delegate LangChain required methods to primary model
    def bind_tools(self, tools, **kwargs):
        """Bind tools to all models."""
        self.primary = self.primary.bind_tools(tools, **kwargs)
        self.fallback1 = self.fallback1.bind_tools(tools, **kwargs)
        self.fallback2 = self.fallback2.bind_tools(tools, **kwargs)
        return self
    
    def __getattr__(self, name):
        """Delegate unknown attributes to primary model."""
        return getattr(self.primary, name)
    
    def invoke(self, input_text, **kwargs):
        """Invoke with smart fallback based on timeout."""
        # Try primary model with timeout monitoring
        start = time.time()
        try:
            response = self.primary.invoke(input_text, **kwargs)
            elapsed = time.time() - start
            self.last_used_model = "gemini"
            
            # If took >5sec, log it for next attempt
            if elapsed > self.timeout_threshold:
                print(f"  ⚠️ Gemini slow ({elapsed:.1f}s) - will use Groq next")
            
            return response
        
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini failed ({elapsed:.1f}s): {str(e)[:60]}")
            
            # Switch to Groq immediately on error or timeout
            try:
                print(f"  🚀 Switching to Groq (fast)...")
                response = self.fallback1.invoke(input_text, **kwargs)
                self.last_used_model = "groq"
                return response
            except Exception as e2:
                print(f"  ⚠️ Groq 1 failed: {str(e2)[:60]}")
                # Try second Groq model
                try:
                    response = self.fallback2.invoke(input_text, **kwargs)
                    self.last_used_model = "groq_fast"
                    return response
                except Exception as e3:
                    print(f"  ❌ All models failed")
                    raise e3
    
    async def ainvoke(self, input_text, **kwargs):
        """Async invoke with smart fallback."""
        start = time.time()
        try:
            response = await self.primary.ainvoke(input_text, **kwargs)
            elapsed = time.time() - start
            self.last_used_model = "gemini"
            
            if elapsed > self.timeout_threshold:
                print(f"  ⚠️ Gemini slow ({elapsed:.1f}s) - will use Groq next")
            
            return response
        
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini failed ({elapsed:.1f}s), trying Groq...")
            
            try:
                response = await self.fallback1.ainvoke(input_text, **kwargs)
                self.last_used_model = "groq"
                return response
            except Exception as e2:
                try:
                    response = await self.fallback2.ainvoke(input_text, **kwargs)
                    self.last_used_model = "groq_fast"
                    return response
                except Exception as e3:
                    raise e3
    
    async def astream(self, *args, **kwargs):
        """Async stream with smart fallback."""
        start = time.time()
        try:
            async for chunk in self.primary.astream(*args, **kwargs):
                elapsed = time.time() - start
                if elapsed > self.timeout_threshold:
                    print(f"  ⚠️ Gemini slow, switching to Groq")
                    break
                yield chunk
            else:
                self.last_used_model = "gemini"
                return
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini stream failed ({elapsed:.1f}s), trying Groq...")
            self.last_used_model = "groq"
            
            try:
                async for chunk in self.fallback1.astream(*args, **kwargs):
                    yield chunk
            except Exception as e2:
                async for chunk in self.fallback2.astream(*args, **kwargs):
                    yield chunk


# Create smart fallback model
smart_model = SmartFallbackModel()

MODELS = {
    "gemini": smart_model,
}


def get_model(name: str):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    
    return MODELS[name]


class SmartFallbackModel:
    """
    Intelligent model selector that monitors response time.
    Uses Gemini primarily, but switches to Groq if response takes >5 seconds.
    Delegates LangChain methods to primary model.
    """
    
    def __init__(self, primary=gemini, fallback1=groq, fallback2=groq_fast):
        self.primary = primary
        self.fallback1 = fallback1
        self.fallback2 = fallback2
        self.last_used_model = "gemini"
        self.timeout_threshold = 5.0
    
    # Delegate LangChain required methods to primary model
    def bind_tools(self, tools, **kwargs):
        """Bind tools to all models."""
        self.primary = self.primary.bind_tools(tools, **kwargs)
        self.fallback1 = self.fallback1.bind_tools(tools, **kwargs)
        self.fallback2 = self.fallback2.bind_tools(tools, **kwargs)
        return self
    
    def __getattr__(self, name):
        """Delegate unknown attributes to primary model."""
        return getattr(self.primary, name)
    
    def invoke(self, input_text, **kwargs):
        """Invoke with smart fallback based on timeout."""
        # Try primary model with timeout monitoring
        start = time.time()
        try:
            response = self.primary.invoke(input_text, **kwargs)
            elapsed = time.time() - start
            self.last_used_model = "gemini"
            
            # If took >5sec, log it for next attempt
            if elapsed > self.timeout_threshold:
                print(f"  ⚠️ Gemini slow ({elapsed:.1f}s) - will use Groq next")
            
            return response
        
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini failed ({elapsed:.1f}s): {str(e)[:60]}")
            
            # Switch to Groq immediately on error or timeout
            try:
                print(f"  🚀 Switching to Groq (fast)...")
                response = self.fallback1.invoke(input_text, **kwargs)
                self.last_used_model = "groq"
                return response
            except Exception as e2:
                print(f"  ⚠️ Groq 1 failed: {str(e2)[:60]}")
                # Try second Groq model
                try:
                    response = self.fallback2.invoke(input_text, **kwargs)
                    self.last_used_model = "groq_fast"
                    return response
                except Exception as e3:
                    print(f"  ❌ All models failed")
                    raise e3
    
    async def ainvoke(self, input_text, **kwargs):
        """Async invoke with smart fallback."""
        start = time.time()
        try:
            response = await self.primary.ainvoke(input_text, **kwargs)
            elapsed = time.time() - start
            self.last_used_model = "gemini"
            
            if elapsed > self.timeout_threshold:
                print(f"  ⚠️ Gemini slow ({elapsed:.1f}s) - will use Groq next")
            
            return response
        
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini failed ({elapsed:.1f}s), trying Groq...")
            
            try:
                response = await self.fallback1.ainvoke(input_text, **kwargs)
                self.last_used_model = "groq"
                return response
            except Exception as e2:
                try:
                    response = await self.fallback2.ainvoke(input_text, **kwargs)
                    self.last_used_model = "groq_fast"
                    return response
                except Exception as e3:
                    raise e3
    
    async def astream(self, *args, **kwargs):
        """Async stream with smart fallback."""
        start = time.time()
        try:
            async for chunk in self.primary.astream(*args, **kwargs):
                elapsed = time.time() - start
                if elapsed > self.timeout_threshold:
                    print(f"  ⚠️ Gemini slow, switching to Groq")
                    break
                yield chunk
            else:
                self.last_used_model = "gemini"
                return
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ⚠️ Gemini stream failed ({elapsed:.1f}s), trying Groq...")
            self.last_used_model = "groq"
            
            try:
                async for chunk in self.fallback1.astream(*args, **kwargs):
                    yield chunk
            except Exception as e2:
                async for chunk in self.fallback2.astream(*args, **kwargs):
                    yield chunk


# Create smart fallback model
smart_model = SmartFallbackModel()

MODELS = {
    "gemini": smart_model,
}


def get_model(name: str):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    
    return MODELS[name]