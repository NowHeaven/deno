// Deno Deploy 入口：纯托管环境版本。
// 与本地版 main.ts 不同，此文件不依赖 .env 文件、本地日志落盘、
// 本地 HTTP 代理或自定义端口监听。
// 如需调整行为，请直接在 Deploy 平台配置环境变量。

const UPSTREAM_CHAT_COMPLETIONS_URL = "https://www.codebuddy.ai/v2/chat/completions";
const DEFAULT_UPSTREAM_TIMEOUT_MS = 300_000;
const REASONING_SUFFIX_PATTERN = /^(gpt-[^(]+)\((low|medium|high|xhigh)\)$/;

const EXPOSED_MODELS = [
  "gpt-5",
  "gpt-5-codex",
  "gpt-5-mini",
  "gpt-5-nano",
  "o4-mini",
  "gpt-5.1",
  "gpt-5.1-codex",
  "gpt-5.1-codex-mini",
  "gpt-5.1-codex-max",
  "gpt-5.2",
  "gpt-5.2-codex",
  "gpt-5.3-codex",
  "gpt-5.4",
  "gemini-2.5-pro",
  "gemini-2.5-flash",
  "gemini-3.0-pro",
  "gemini-3.1-pro",
  "glm-4.6",
  "deepseek-0324",
  "hunyuan-codecmp-code-assistant",
  "claude-sonnet-4.5",
  "claude-haiku-4.5",
  "claude-sonnet-4.6",
  "claude-opus-4.6",
] as const;

const MODEL_MAPPING: Record<string, string> = {
  "glm-4.6": "auto-chat",
  "deepseek-0324": "nes-1.2",
  "hunyuan-codecmp-code-assistant": "completion-1.0",
  "claude-sonnet-4.5": "codewise-default-cw-api-2",
  "claude-haiku-4.5": "codewise-default-cw-api-3",
  "claude-sonnet-4.6": "codewise-default-cw-api-4",
};

type ReasoningEffort = "low" | "medium" | "high" | "xhigh";
type UpstreamHeaderProfile = "plain" | "cli-lite";

const DEFAULT_UPSTREAM_HEADER_PROFILE: UpstreamHeaderProfile = "cli-lite";

interface ProxyConfig {
  upstreamTimeoutMs: number;
  upstreamHeaderProfile: UpstreamHeaderProfile;
}

interface ChatCompletionsRequest extends Record<string, unknown> {
  model?: unknown;
  messages?: unknown;
  stream?: unknown;
  n?: unknown;
  reasoning_effort?: unknown;
}

interface ResolvedModel {
  originalModel: string;
  baseModel: string;
  upstreamModel: string;
  reasoningEffort?: ReasoningEffort;
}

interface UpstreamAbortContext {
  signal: AbortSignal;
  abort: (reason?: unknown) => void;
  cleanup: () => void;
  isTimedOut: () => boolean;
}

interface AggregationState {
  id?: string;
  model?: string;
  created?: number;
  content: string;
  finishReason: string | null;
  usage?: Record<string, unknown>;
  functionCall?: AggregatedFunctionCallState;
  toolCalls: AggregatedToolCallState[];
}

interface AggregatedFunctionCallState {
  name?: string;
  arguments: string;
}

interface AggregatedToolCallState {
  index: number;
  id?: string;
  type?: string;
  function?: {
    name?: string;
    arguments: string;
  };
}

const config: ProxyConfig = {
  upstreamTimeoutMs: parsePositiveInteger(
    Deno.env.get("UPSTREAM_TIMEOUT_MS"),
    DEFAULT_UPSTREAM_TIMEOUT_MS,
  ),
  upstreamHeaderProfile: parseUpstreamHeaderProfile(
    Deno.env.get("UPSTREAM_HEADER_PROFILE"),
  ),
};

Deno.serve((request) => handleRequest(request, config));

async function handleRequest(request: Request, config: ProxyConfig): Promise<Response> {
  const requestId = crypto.randomUUID();
  const url = new URL(request.url);

  try {
    if (url.pathname === "/healthz") {
      if (request.method !== "GET") {
        return respondWithLocalError(
          requestId,
          405,
          "method_not_allowed",
          "方法不对",
          "invalid_request_error",
          null,
          { Allow: "GET" },
        );
      }

      return jsonResponse({ ok: true, request_id: requestId }, 200);
    }

    if (url.pathname === "/v1/models") {
      if (request.method !== "GET") {
        return respondWithLocalError(
          requestId,
          405,
          "method_not_allowed",
          "方法不对",
          "invalid_request_error",
          null,
          { Allow: "GET" },
        );
      }

      return jsonResponse(buildModelsResponse(), 200);
    }

    if (url.pathname === "/v1/chat/completions") {
      if (request.method !== "POST") {
        return respondWithLocalError(
          requestId,
          405,
          "method_not_allowed",
          "方法不对",
          "invalid_request_error",
          null,
          { Allow: "POST" },
        );
      }

      return await handleChatCompletions(request, config, requestId);
    }

    return respondWithLocalError(
      requestId,
      404,
      "not_found",
      "路径不存在",
      "invalid_request_error",
    );
  } catch (error) {
    if (request.signal.aborted) {
      return new Response(null, { status: 499 });
    }

    console.error(`[proxy] request ${requestId} failed: ${formatUnknownError(error)}`);
    return respondWithLocalError(
      requestId,
      500,
      "internal_proxy_error",
      "代理内部异常",
      "server_error",
    );
  }
}

async function handleChatCompletions(
  request: Request,
  config: ProxyConfig,
  requestId: string,
): Promise<Response> {
  const authorization = parseAuthorizationHeader(request.headers.get("authorization"));

  if (authorization.kind === "missing") {
    return respondWithLocalError(
      requestId,
      401,
      "missing_authorization",
      "缺 Authorization",
      "authentication_error",
      "Authorization",
    );
  }

  if (authorization.kind === "invalid") {
    return respondWithLocalError(
      requestId,
      401,
      "invalid_authorization",
      "Authorization 格式错误",
      "authentication_error",
      "Authorization",
    );
  }

  const rawBody = await request.text();

  let parsedBody: ChatCompletionsRequest;
  try {
    const parsed = JSON.parse(rawBody) as unknown;
    if (!isRecord(parsed)) {
      throw new Error("body is not a JSON object");
    }
    parsedBody = parsed as ChatCompletionsRequest;
  } catch {
    return respondWithLocalError(
      requestId,
      400,
      "invalid_json",
      "body 不是 JSON",
      "invalid_request_error",
    );
  }

  if (typeof parsedBody.model !== "string" || !Array.isArray(parsedBody.messages)) {
    return respondWithLocalError(
      requestId,
      400,
      "missing_required_fields",
      "body 缺 model / messages",
      "invalid_request_error",
    );
  }

  const clientWantsStream = parsedBody.stream === true;
  if (!clientWantsStream && parsedBody.n !== undefined && parsedBody.n !== 1) {
    return respondWithLocalError(
      requestId,
      400,
      "unsupported_n_for_nonstream",
      "stream=false 时第一版仅支持 n=1",
      "invalid_request_error",
      "n",
    );
  }

  const resolvedModel = resolveModel(parsedBody.model);
  const upstreamBody: Record<string, unknown> = {
    ...parsedBody,
    model: resolvedModel.upstreamModel,
    stream: true,
  };

  if (resolvedModel.reasoningEffort) {
    upstreamBody.reasoning_effort = resolvedModel.reasoningEffort;
  }

  const upstreamHeaders = buildUpstreamHeaders(
    authorization.token,
    requestId,
    config.upstreamHeaderProfile,
  );
  const upstreamAbortContext = createUpstreamAbortContext(
    request.signal,
    config.upstreamTimeoutMs,
  );

  let upstreamResponse: Response;
  try {
    upstreamResponse = await fetch(UPSTREAM_CHAT_COMPLETIONS_URL, {
      method: "POST",
      headers: upstreamHeaders,
      body: JSON.stringify(upstreamBody),
      signal: upstreamAbortContext.signal,
    });
  } catch (error) {
    upstreamAbortContext.cleanup();

    if (upstreamAbortContext.isTimedOut()) {
      return respondWithLocalError(
        requestId,
        504,
        "upstream_timeout",
        "上游超时",
        "api_connection_error",
      );
    }

    if (request.signal.aborted) {
      return new Response(null, { status: 499 });
    }

    console.error(`[proxy] upstream connection failed (${requestId}): ${formatUnknownError(error)}`);
    return respondWithLocalError(
      requestId,
      502,
      "upstream_connection_failed",
      "上游连接失败",
      "api_connection_error",
    );
  }

  const upstreamContentType = upstreamResponse.headers.get("content-type");

  if (clientWantsStream) {
    return streamUpstreamResponse(upstreamResponse, upstreamAbortContext);
  }

  if (!upstreamResponse.ok || !isEventStreamContentType(upstreamContentType)) {
    try {
      const materializedResponse = await materializeUpstreamResponse(upstreamResponse);
      upstreamAbortContext.cleanup();
      return materializedResponse;
    } catch (error) {
      upstreamAbortContext.cleanup();

      if (upstreamAbortContext.isTimedOut()) {
        return respondWithLocalError(
          requestId,
          504,
          "upstream_timeout",
          "上游超时",
          "api_connection_error",
        );
      }

      if (request.signal.aborted) {
        return new Response(null, { status: 499 });
      }

      console.error(`[proxy] upstream response read failed (${requestId}): ${formatUnknownError(error)}`);
      return respondWithLocalError(
        requestId,
        502,
        "upstream_response_read_failed",
        "上游连接失败",
        "api_connection_error",
      );
    }
  }

  // TODO: 完整兼容 SSE -> ChatCompletion JSON 聚合（按 choice.index 聚合、tool_calls 聚合等）。
  try {
    const aggregatedPayload = await aggregateEventStreamToChatCompletion(
      upstreamResponse.body,
      resolvedModel.originalModel,
    );

    upstreamAbortContext.cleanup();
    return jsonResponse(aggregatedPayload, 200);
  } catch (error) {
    upstreamAbortContext.cleanup();

    if (upstreamAbortContext.isTimedOut()) {
      return respondWithLocalError(
        requestId,
        504,
        "upstream_timeout",
        "上游超时",
        "api_connection_error",
      );
    }

    if (request.signal.aborted) {
      return new Response(null, { status: 499 });
    }

    console.error(`[proxy] non-stream aggregation failed (${requestId}): ${formatUnknownError(error)}`);
    return respondWithLocalError(
      requestId,
      502,
      "nonstream_aggregation_failed",
      "上游流式响应聚合失败",
      "api_connection_error",
    );
  }
}

function buildModelsResponse(): Record<string, unknown> {
  return {
    object: "list",
    data: EXPOSED_MODELS.map((model) => ({
      id: model,
      object: "model",
      created: 0,
      owned_by: "codebuddy-proxy",
    })),
  };
}

function resolveModel(model: string): ResolvedModel {
  const match = model.match(REASONING_SUFFIX_PATTERN);
  const baseModel = match?.[1] ?? model;
  const reasoningEffort = match?.[2] as ReasoningEffort | undefined;
  const upstreamModel = MODEL_MAPPING[baseModel] ?? baseModel;

  return {
    originalModel: model,
    baseModel,
    upstreamModel,
    reasoningEffort,
  };
}

function buildUpstreamHeaders(
  apiKey: string,
  requestId: string,
  profile: UpstreamHeaderProfile,
): Headers {
  const headers = new Headers();
  headers.set("Authorization", `Bearer ${apiKey}`);
  headers.set("Content-Type", "application/json");

  if (profile === "cli-lite") {
    headers.set("User-Agent", "CLI/2.63.4 CodeBuddy/2.63.4");
    headers.set("X-Domain", "www.codebuddy.ai");
    headers.set("X-IDE-Name", "CLI");
    headers.set("X-IDE-Type", "CLI");
    headers.set("X-IDE-Version", "2.63.4");
    headers.set("X-Agent-Intent", "craft");
    headers.set("X-Product", "SaaS");
    headers.set("x-requested-with", "XMLHttpRequest");
    headers.set("X-Request-ID", requestId);
    headers.set("X-Conversation-Request-ID", crypto.randomUUID());
  }

  return headers;
}

function createUpstreamAbortContext(
  requestSignal: AbortSignal,
  timeoutMs: number,
): UpstreamAbortContext {
  const controller = new AbortController();
  let timedOut = false;

  const onClientAbort = () => {
    if (!controller.signal.aborted) {
      controller.abort(new DOMException("Client disconnected", "AbortError"));
    }
  };

  requestSignal.addEventListener("abort", onClientAbort, { once: true });

  const timeoutId = setTimeout(() => {
    timedOut = true;
    if (!controller.signal.aborted) {
      controller.abort(new DOMException("Upstream timeout", "AbortError"));
    }
  }, timeoutMs);

  return {
    signal: controller.signal,
    abort(reason?: unknown) {
      if (!controller.signal.aborted) {
        controller.abort(reason);
      }
    },
    cleanup() {
      clearTimeout(timeoutId);
      requestSignal.removeEventListener("abort", onClientAbort);
    },
    isTimedOut() {
      return timedOut;
    },
  };
}

function streamUpstreamResponse(
  upstreamResponse: Response,
  upstreamAbortContext: UpstreamAbortContext,
): Response {
  const headers = cloneResponseHeaders(upstreamResponse.headers);
  const reader = upstreamResponse.body?.getReader();

  if (!reader) {
    upstreamAbortContext.cleanup();
    return new Response(null, {
      status: upstreamResponse.status,
      headers,
    });
  }

  let finalized = false;

  const finalize = () => {
    if (finalized) {
      return;
    }
    finalized = true;
    upstreamAbortContext.cleanup();
  };

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      void (async () => {
        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) {
              break;
            }

            if (value) {
              controller.enqueue(value);
            }
          }

          controller.close();
        } catch (error) {
          try {
            controller.error(error);
          } catch {
            controller.close();
          }
        } finally {
          finalize();
        }
      })();
    },
    cancel(reason) {
      upstreamAbortContext.abort(reason);
      void reader.cancel(reason).catch(() => undefined);
      finalize();
    },
  });

  return new Response(stream, {
    status: upstreamResponse.status,
    headers,
  });
}

async function materializeUpstreamResponse(
  upstreamResponse: Response,
): Promise<Response> {
  const headers = cloneResponseHeaders(upstreamResponse.headers);

  if (!upstreamResponse.body) {
    return new Response(null, {
      status: upstreamResponse.status,
      headers,
    });
  }

  const bytes = new Uint8Array(await upstreamResponse.arrayBuffer());

  return new Response(bytes, {
    status: upstreamResponse.status,
    headers,
  });
}

async function aggregateEventStreamToChatCompletion(
  body: ReadableStream<Uint8Array> | null,
  fallbackModel: string,
): Promise<Record<string, unknown>> {
  if (!body) {
    return buildAggregatedResponse(
      {
        content: "",
        finishReason: "stop",
        toolCalls: [],
      },
      fallbackModel,
    );
  }

  const reader = body.getReader();
  const decoder = new TextDecoder();
  const state: AggregationState = {
    content: "",
    finishReason: null,
    toolCalls: [],
  };

  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      const tail = decoder.decode();
      if (tail) {
        buffer += tail;
      }
      break;
    }

    const text = decoder.decode(value, { stream: true });
    buffer += text;

    buffer = consumeSseBuffer(buffer, state);
  }

  if (buffer.trim().length > 0) {
    consumeSseEventBlock(buffer, state);
  }

  return buildAggregatedResponse(state, fallbackModel);
}

function consumeSseBuffer(buffer: string, state: AggregationState): string {
  while (true) {
    const separatorMatch = buffer.match(/\r?\n\r?\n/);
    if (!separatorMatch || separatorMatch.index === undefined) {
      return buffer;
    }

    const eventBlock = buffer.slice(0, separatorMatch.index);
    buffer = buffer.slice(separatorMatch.index + separatorMatch[0].length);
    consumeSseEventBlock(eventBlock, state);
  }
}

function getOrCreateToolCallState(
  state: AggregationState,
  index: number,
): AggregatedToolCallState {
  const existing = state.toolCalls.find((toolCall) => toolCall.index === index);
  if (existing) {
    return existing;
  }

  const created: AggregatedToolCallState = { index };
  state.toolCalls.push(created);
  return created;
}

function preferNonEmptyString(
  currentValue: string | undefined,
  incomingValue: unknown,
): string | undefined {
  if (typeof incomingValue !== "string" || incomingValue.length === 0) {
    return currentValue;
  }

  return incomingValue;
}

function mergeFunctionCallDelta(
  state: AggregationState,
  functionCall: Record<string, unknown>,
): void {
  state.functionCall ??= { arguments: "" };

  state.functionCall.name = preferNonEmptyString(state.functionCall.name, functionCall.name);
  if (typeof functionCall.arguments === "string") {
    state.functionCall.arguments += functionCall.arguments;
  }
}

function mergeFunctionCallMessage(
  state: AggregationState,
  functionCall: Record<string, unknown>,
): void {
  state.functionCall ??= { arguments: "" };

  state.functionCall.name = preferNonEmptyString(state.functionCall.name, functionCall.name);
  if (typeof functionCall.arguments === "string") {
    state.functionCall.arguments = functionCall.arguments;
  }
}

function mergeToolCallsDelta(
  state: AggregationState,
  toolCalls: unknown[],
): void {
  for (const toolCall of toolCalls) {
    if (!isRecord(toolCall)) {
      continue;
    }

    const index = toolCall.index;
    if (typeof index !== "number" || !Number.isInteger(index) || index < 0) {
      continue;
    }

    const aggregatedToolCall = getOrCreateToolCallState(state, index);
    if (typeof toolCall.id === "string") {
      aggregatedToolCall.id = toolCall.id;
    }
    if (typeof toolCall.type === "string") {
      aggregatedToolCall.type = toolCall.type;
    }

    const toolFunction = toolCall.function;
    if (!isRecord(toolFunction)) {
      continue;
    }

    aggregatedToolCall.function ??= { arguments: "" };
    aggregatedToolCall.function.name = preferNonEmptyString(
      aggregatedToolCall.function.name,
      toolFunction.name,
    );
    if (typeof toolFunction.arguments === "string") {
      aggregatedToolCall.function.arguments += toolFunction.arguments;
    }
  }
}

function mergeToolCallsMessage(
  state: AggregationState,
  toolCalls: unknown[],
): void {
  for (const toolCall of toolCalls) {
    if (!isRecord(toolCall)) {
      continue;
    }

    const index = toolCall.index;
    if (typeof index !== "number" || !Number.isInteger(index) || index < 0) {
      continue;
    }

    const aggregatedToolCall = getOrCreateToolCallState(state, index);
    if (typeof toolCall.id === "string") {
      aggregatedToolCall.id = toolCall.id;
    }
    if (typeof toolCall.type === "string") {
      aggregatedToolCall.type = toolCall.type;
    }

    const toolFunction = toolCall.function;
    if (!isRecord(toolFunction)) {
      continue;
    }

    aggregatedToolCall.function ??= { arguments: "" };
    aggregatedToolCall.function.name = preferNonEmptyString(
      aggregatedToolCall.function.name,
      toolFunction.name,
    );
    if (typeof toolFunction.arguments === "string") {
      aggregatedToolCall.function.arguments = toolFunction.arguments;
    }
  }
}

function hasStructuredToolResult(state: AggregationState): boolean {
  return state.toolCalls.length > 0 || state.functionCall !== undefined;
}

function consumeSseEventBlock(eventBlock: string, state: AggregationState): void {
  const payload = extractSseDataPayload(eventBlock);
  if (!payload || payload === "[DONE]") {
    return;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(payload);
  } catch {
    return;
  }

  if (!isRecord(parsed)) {
    return;
  }

  if (!state.id && typeof parsed.id === "string") {
    state.id = parsed.id;
  }
  if (!state.model && typeof parsed.model === "string") {
    state.model = parsed.model;
  }
  if (!state.created && typeof parsed.created === "number") {
    state.created = parsed.created;
  }
  if (isRecord(parsed.usage)) {
    state.usage = parsed.usage;
  }

  const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
  for (const choice of choices) {
    if (!isRecord(choice)) {
      continue;
    }

    if (choice.index !== 0) {
      continue;
    }

    if (typeof choice.finish_reason === "string" || choice.finish_reason === null) {
      state.finishReason = choice.finish_reason;
    }

    const delta = choice.delta;
    if (isRecord(delta)) {
      if (Array.isArray(delta.tool_calls)) {
        mergeToolCallsDelta(state, delta.tool_calls);
      }
      if (isRecord(delta.function_call)) {
        mergeFunctionCallDelta(state, delta.function_call);
      }
      if (typeof delta.content === "string") {
        state.content += delta.content;
      }
    }

    const message = choice.message;
    if (isRecord(message)) {
      if (Array.isArray(message.tool_calls)) {
        mergeToolCallsMessage(state, message.tool_calls);
      }
      if (isRecord(message.function_call)) {
        mergeFunctionCallMessage(state, message.function_call);
      }
      if (typeof message.content === "string") {
        state.content = message.content;
      }
    }
  }
}

function extractSseDataPayload(eventBlock: string): string | null {
  const dataLines: string[] = [];

  for (const line of eventBlock.split(/\r?\n/)) {
    if (!line.startsWith("data:")) {
      continue;
    }

    dataLines.push(line.slice(5).replace(/^\s/, ""));
  }

  if (dataLines.length === 0) {
    return null;
  }

  return dataLines.join("\n");
}

function buildAggregatedResponse(
  state: AggregationState,
  fallbackModel: string,
): Record<string, unknown> {
  const created = state.created ?? Math.floor(Date.now() / 1000);
  const model = state.model ?? fallbackModel;
  const content = state.content.length > 0
    ? state.content
    : hasStructuredToolResult(state)
    ? null
    : "";
  const message: Record<string, unknown> = {
    role: "assistant",
    content,
  };

  if (state.functionCall) {
    message.function_call = {
      name: state.functionCall.name ?? "",
      arguments: state.functionCall.arguments,
    };
  }

  if (state.toolCalls.length > 0) {
    message.tool_calls = state.toolCalls
      .slice()
      .sort((left, right) => left.index - right.index)
      .map((toolCall) => ({
        id: toolCall.id,
        type: toolCall.type ?? "function",
        function: {
          name: toolCall.function?.name ?? "",
          arguments: toolCall.function?.arguments ?? "",
        },
      }));
  }

  return {
    id: state.id ?? `chatcmpl-${crypto.randomUUID()}`,
    object: "chat.completion",
    created,
    model,
    choices: [
      {
        index: 0,
        message,
        finish_reason: state.finishReason ?? "stop",
      },
    ],
    usage: state.usage ?? {
      prompt_tokens: 0,
      completion_tokens: 0,
      total_tokens: 0,
    },
  };
}

function parseAuthorizationHeader(value: string | null):
  | { kind: "missing" }
  | { kind: "invalid" }
  | { kind: "ok"; token: string } {
  if (!value) {
    return { kind: "missing" };
  }

  const match = value.match(/^\s*Bearer\s+(.+?)\s*$/i);
  if (!match || match[1].trim().length === 0) {
    return { kind: "invalid" };
  }

  return {
    kind: "ok",
    token: match[1].trim(),
  };
}

function respondWithLocalError(
  requestId: string,
  status: number,
  code: string,
  message: string,
  type = "invalid_request_error",
  param: string | null = null,
  headersInit?: HeadersInit,
): Response {
  return jsonResponse(
    {
      error: {
        message: `代理本地错误: ${message}`,
        type,
        param,
        code,
        request_id: requestId,
      },
    },
    status,
    headersInit,
  );
}

function jsonResponse(
  payload: unknown,
  status = 200,
  headersInit?: HeadersInit,
): Response {
  const headers = new Headers(headersInit);
  headers.set("content-type", "application/json; charset=utf-8");
  return new Response(JSON.stringify(payload), {
    status,
    headers,
  });
}

function cloneResponseHeaders(source: Headers): Headers {
  const headers = new Headers(source);
  headers.delete("content-length");
  headers.delete("transfer-encoding");
  headers.delete("connection");
  headers.delete("keep-alive");
  return headers;
}

function isEventStreamContentType(contentType: string | null): boolean {
  return contentType?.toLowerCase().includes("text/event-stream") ?? false;
}

function parsePositiveInteger(value: string | undefined, fallback: number): number {
  if (!value) {
    return fallback;
  }

  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function parseUpstreamHeaderProfile(value: string | undefined): UpstreamHeaderProfile {
  return value === "plain" ? "plain" : DEFAULT_UPSTREAM_HEADER_PROFILE;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function formatUnknownError(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  if (typeof error === "string") {
    return error;
  }

  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}
