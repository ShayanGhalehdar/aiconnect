// The agent loop run in the browser: the user's model answers or asks for tools, the site's tools
// run, their results go back to the model, until it answers in plain text. A tool runs only when the
// loop offered it to the model at that step: a call to any other name gets a tool error and stays out of
// the site's tools. With the conversation's guards, the loop stops a question that tries to take over
// the model before it leaves the page, sends the instructions and the tool results in their salted
// envelopes, and checks the answer at each piece it streams: from the first piece that trips a guard,
// the text stops reaching the page, the model's answer is cut, and the loop throws a `GuardStop`. The
// pieces before that one already reached the page, and the visitor's browser holds the whole answer:
// what must stay out of a visitor's reach is held back on the site's server (see `checkToolResult`). An answer
// that reached its token limit while it wrote tool calls runs none of them and ends with `answer_interrupted`,
// as does an answer that ends without any text where the visitor expects one. A tool's images reach the model
// only with `toolImages`, drawn again and within one budget per request (toolResults.ts); without it, the model
// reads a text stand in for each one, and so does `onToolResult`. With `approval`, each call the loop may run passes
// the approval gate first (approval/approvalGate.ts), and the model reads the SDK's approval instructions after the
// site's own. A call runs, and reaches the gate, only with an object as its arguments: a JSON text that holds one is
// read once where the loop reads the answer, and a call with any other value reads a tool error (toolArguments.ts).

import { answerPiece } from './answerSteps.ts';
import { DENIED, gateToolCall, memoryOf } from './approval/approvalGate.ts';
import type { ConversationApproval } from './approval/approvalGate.ts';
import { withApprovalInstructions } from './approval/approvalInstructions.ts';
import { checkApprovalPolicy } from './approval/approvalPolicy.ts';
import { readChangesData, withChangesDataArgument } from './approval/readOnlyClaim.ts';
import type { ApprovalMemory } from './approval/approvalMemory.ts';
import { eitherSignal } from './eitherSignal.ts';
import { GuardStop } from './guards/chatGuard.ts';
import type { ChatGuard } from './guards/chatGuard.ts';
import type { AnswerStop } from './guards/policy.ts';
import { answerCallArguments, isArgumentObject } from './toolArguments.ts';
import { toolError } from './toolError.ts';
import {
  NOT_AN_OBJECT, interruptedResultOf, resumeWaiting, runAllowedCall, runToolCall, waitingCalls,
} from './toolLoopCalls.ts';
import type { ResumedWait } from './toolLoopCalls.ts';
import { toolResultsForModel } from './toolResults.ts';
import type {
  AssistantMessage, ChatMessage, ChatResponse, ProviderSession, ToolCall, ToolDefinition, ToolSource,
} from './types.ts';
import { untilStopped } from './untilStopped.ts';
import { WalletRequestError } from './walletProvider.ts';

const DEFAULT_MAX_STEPS = 6;
// The tool calls run for one answer of the model. The calls past it get a tool error.
const DEFAULT_MAX_TOOL_CALLS = 8;
const NOT_OFFERED = toolError('this tool is not available');
const TOO_MANY_CALLS = toolError('too many tool calls in one answer');
// A call that carries the id of an earlier call of the same answer. It does not run, as Hermes drops a call that
// repeats an earlier one of its turn (run_agent.py, `_deduplicate_tool_calls`): the interface shows one activity per
// id, and the repeat would run the action a second time.
const REPEATED_CALL = toolError('this call repeats the id of an earlier call of the same answer, so it did not run');
// The status of an answer that stopped in its middle, as a web account gives it (openAiCompatibleSession.ts).
const INTERRUPTED_STATUS = 502;
// The status of a question whose site's tools could not be loaded.
const TOOLS_FAILED_STATUS = 502;

export interface ConversationHooks {
  onText?: (delta: string) => void;
  onToolCall?: (call: ToolCall) => void;
  // The tool's own result, outside the envelope the model reads: its text, as the site's tool returned it, or for a
  // result with images, the JSON document of `toolResultStandIn`, which describes each image.
  onToolResult?: (call: ToolCall, result: string) => void;
}

export interface ConversationOptions extends ConversationHooks {
  session: ProviderSession;
  messages: ChatMessage[];
  tools?: ToolSource;
  maxSteps?: number;
  maxToolCalls?: number;
  signal?: AbortSignal;
  // The guards of the conversation, from `createChatGuard`, kept for all its questions.
  guard?: ChatGuard;
  // Whether the images of the tool results reach the model: true when the site allows them and the connection
  // takes them (`takesToolImages`).
  toolImages?: boolean;
  // Tool approval: the site's policy, the card the interface shows and the conversation's memory. Without it, every
  // call the model was offered runs as soon as the model asks.
  approval?: ConversationApproval;
  // A call the Auto classifier blocked that the visitor allowed anyway: the run runs it once, then asks the model.
  allowedCall?: ToolCall;
}

// The answer's text as it streams, checked with everything streamed before it in the question.
export interface StreamWatch {
  onText: (delta: string) => void;
  // A tool call the page is shown: the text after it opens a paragraph of its own.
  toolCalled: () => void;
  stopped: () => AnswerStop | null;
}

export interface ConversationRun {
  options: ConversationOptions;
  // The messages the model reads before the run's own: the site's, with the approval instructions when it has any.
  history: ChatMessage[];
  added: ChatMessage[];
  approvalMemory?: ApprovalMemory;
  signal?: AbortSignal;
  watch?: StreamWatch;
}

// The text is joined as the page joins it, with `answerPiece` and the same tool calls. Read end to end, a
// step that ended on an address ran into the next one's first word, as `https://shop.example` and `Here`
// read as the host `shop.examplehere`, and stopped an answer the guard allows. The answer has a guard of its
// own, which reads each piece once: checked whole at every piece, a 40 KB answer cost over 10,000 reads of
// the text so far.
function watchStream(guard: ChatGuard, onText: ConversationHooks['onText'], cut: () => void): StreamWatch {
  const answer = guard.answerStream();
  let streamed = '';
  let opensStep = false;
  let stop: AnswerStop | null = null;
  return {
    onText: (delta) => {
      if (stop) {
        return;
      }
      const piece = answerPiece(streamed, delta, opensStep);
      streamed += piece;
      opensStep = false;
      const verdict = answer.add(piece);
      if (!verdict.ok) {
        stop = verdict.reason;
        cut();
        return;
      }
      onText?.(delta);
    },
    toolCalled: () => {
      opensStep = true;
    },
    stopped: () => stop,
  };
}

// The guarded run of a question: its question checked, and a signal that also cuts the model's answer
// when the stream trips a guard.
function startRun(options: ConversationOptions): ConversationRun {
  const { guard, approval } = options;
  if (approval) {
    checkApprovalPolicy(approval.policy);
  }
  const history = approval ? withApprovalInstructions(options.messages) : options.messages;
  const approvalMemory = approval ? memoryOf(approval) : undefined;
  if (!guard) {
    return { options, history, added: [], approvalMemory, signal: options.signal };
  }
  guard.remember(options.messages);
  const question = options.messages.findLast((message) => message.role === 'user');
  const verdict = question ? guard.checkQuestion(question.content) : { ok: true as const };
  if (!verdict.ok) {
    throw new GuardStop('question', verdict.reason);
  }
  const cut = new AbortController();
  const signal = eitherSignal(options.signal, cut.signal);
  const watch = watchStream(guard, options.onText, () => cut.abort());
  return { options, history, added: [], approvalMemory, signal, watch };
}

// The model receives each tool's name, description and input schema. A tool's title and annotations are for the
// site's interface and the approval gate, so they never reach the wallet or a provider.
// With approval, a tool labelled read only gains the argument by which the model says a call changes data
// (approval/readOnlyClaim.ts).
function modelTools(tools: ToolDefinition[] | undefined, approval: boolean): ToolDefinition[] | undefined {
  return tools?.map((offered) => {
    const tool = approval ? withChangesDataArgument(offered) : offered;
    return { name: tool.name, description: tool.description, inputSchema: tool.inputSchema };
  });
}

async function askModel(run: ConversationRun, tools?: ToolDefinition[]): Promise<ChatResponse> {
  const { options, signal, watch } = run;
  const messages = toolResultsForModel([...run.history, ...run.added], options.toolImages === true);
  let response: ChatResponse;
  try {
    response = await options.session.chat({
      messages: options.guard ? options.guard.forModel(messages) : messages,
      tools: modelTools(tools, Boolean(options.approval)),
      signal,
      onText: watch ? watch.onText : options.onText,
    });
  } catch (error) {
    const stop = watch?.stopped();
    throw stop ? new GuardStop('answer', stop) : error;
  }
  const stop = watch?.stopped();
  if (stop) {
    throw new GuardStop('answer', stop);
  }
  // A provider that answers in one piece streams nothing, so the whole answer is checked as well.
  const verdict = options.guard?.checkAnswer(response.message.content);
  if (verdict && !verdict.ok) {
    throw new GuardStop('answer', verdict.reason);
  }
  return response;
}

// An answer that stopped in its middle, which the visitor can ask again.
function interrupted(message: string): WalletRequestError {
  return new WalletRequestError(message, INTERRUPTED_STATUS, undefined, 'answer_interrupted');
}

// Tools that cannot be loaded stop the question with their code, which the site words for the visitor, whatever
// status their error carries: a 503 from the site's server is not the visitor's AI failing. Their own message stays
// for the site's developer, and a failure that already carries its code, such as the wallet's, keeps it. A tool that
// fails once called answers the model, which says so. The source's error stays as the cause, as `new Error(message,
// { cause })` would keep it, so a headless site can still read the status its server gave.
function toolsFailed(error: unknown): WalletRequestError {
  const message = error instanceof Error ? error.message : String(error);
  const failed = new WalletRequestError(`The site's tools failed: ${message}`, TOOLS_FAILED_STATUS, undefined,
    'site_tools_failed');
  Object.defineProperty(failed, 'cause', { value: error, writable: true, configurable: true });
  return failed;
}

// An answer that reached its token limit with tool calls was cut while it wrote them, so the arguments of the
// last one at least are unfinished. None of its calls runs.
function refuseCutToolCalls({ message, finishReason }: ChatResponse): void {
  if (finishReason === 'length' && message.toolCalls?.length) {
    throw interrupted('The answer reached its token limit in the middle of a tool call');
  }
}

// An answer that ends without any text leaves the visitor a blank turn: the token limit cut it before its text,
// as it cuts a reasoning model that spent its tokens thinking, or the provider's filter stopped it. A model that
// ends normally once its tools ran may add nothing, since the site shows the tools' results. An answer the
// visitor stopped ends as they asked.
function refuseEmptyAnswer(run: ConversationRun, { message, finishReason }: ChatResponse): void {
  if (message.content.trim() || run.options.signal?.aborted) {
    return;
  }
  const toolsRan = run.added.some((added) => added.role === 'tool');
  if (finishReason !== 'stop' || !toolsRan) {
    throw interrupted(`The answer ended without any text, with the finish reason ${finishReason}`);
  }
}

// The tools of one step: the site's source and the definitions the model was offered at that step.
interface OfferedTools {
  source: ToolSource;
  definitions: ToolDefinition[];
}

// The result the model reads for a call that did not run.
const refusalMessage = (call: ToolCall, content: string): ChatMessage => (
  { role: 'tool', toolCallId: call.id, name: call.name, content }
);

// Where the calls of one answer stand: the ids already answered, and how many of its calls ran.
interface AnswerCount {
  answered: Set<string>;
  ran: number;
  limit: number;
}

// The tool error a call gets in place of its run: its id repeats an earlier call of the answer, its tool was not
// offered, its arguments are not an object, or the answer already ran its share of tools. The words are fixed, since a
// name or a value the model wrote is no tool result for an answer to repeat.
function refusalOf(call: ToolCall, offered: ToolDefinition[], count: AnswerCount): ChatMessage | null {
  const refuse = (content: string): ChatMessage => refusalMessage(call, content);
  if (count.answered.has(call.id)) {
    return refuse(REPEATED_CALL);
  }
  if (!offered.some((definition) => definition.name === call.name)) {
    return refuse(NOT_OFFERED);
  }
  if (!isArgumentObject(call.arguments)) {
    return refuse(NOT_AN_OBJECT);
  }
  return count.ran < count.limit ? null : refuse(TOO_MANY_CALLS);
}

// What the approval gate settles for a call: the message the model reads in place of its run, or the run, with the
// approval token of a call the visitor's factor confirmed. The gate reads the conversation as the site gave it, the
// calls of this answer included.
type Approved = { refusal: ChatMessage } | { approvalToken?: string };
type ReadCall = ReturnType<typeof readChangesData>;

async function approvalOf(
  run: ConversationRun, { call, changesData }: ReadCall, tools: OfferedTools, results: ChatMessage[],
): Promise<Approved> {
  const { options, approvalMemory } = run;
  if (!options.approval || !approvalMemory) {
    return {};
  }
  const outcome = await gateToolCall({
    approval: options.approval, memory: approvalMemory, classifier: options.approval.classifier ?? options.session,
    offered: tools.definitions, messages: [...options.messages, ...run.added, ...results], signal: run.signal,
  }, call, changesData);
  if (!('refusal' in outcome)) {
    return outcome;
  }
  // A call the visitor saw on a card or as a block opens a paragraph, as the page opens one on its update. A call a
  // rule denied stays out of the page, as a call to a tool not offered does.
  if (outcome.refusal !== DENIED) {
    run.watch?.toolCalled();
  }
  return { refusal: refusalMessage(call, outcome.refusal) };
}

// The call as the gate, the hooks and the tool read it. With approval, the model's word on a tool labelled read only
// leaves the call first. A refused call is read as it came, since nothing reads it but its refusal.
function readCall(run: ConversationRun, asked: ToolCall, offered: ToolDefinition[], refused: boolean): ReadCall {
  return run.options.approval && !refused ? readChangesData(asked, offered) : { call: asked, changesData: false };
}

// Answers every call of one model answer, so each call keeps its result in the conversation. A stopped
// conversation runs no further tool. Each call id runs at most once per answer: a later call with the same id reads
// that it did not run, passes no gate and reaches no hook. A call whose arguments are not an object passes no gate and
// reaches no hook either. The calls of an answer an earlier run left without results,
// which the source holds (`resumed`), pass the approval gate as any call does, and the source gives each one's result
// without running the tool: a resumed call the visitor declines, or whose card expires, has its task cancelled and
// reads the refusal.
async function answerToolCalls(run: ConversationRun, calls: ToolCall[], tools: OfferedTools,
  resumed?: ReadonlyMap<string, ResumedWait | null>): Promise<ChatMessage[]> {
  const { options } = run;
  const count: AnswerCount = { answered: new Set(), ran: 0, limit: options.maxToolCalls ?? DEFAULT_MAX_TOOL_CALLS };
  const results: ChatMessage[] = [];
  for (const asked of calls) {
    run.signal?.throwIfAborted();
    const repeated = count.answered.has(asked.id);
    const refused = refusalOf(asked, tools.definitions, count);
    count.answered.add(asked.id);
    const read = readCall(run, asked, tools.definitions, refused !== null);
    const { call } = read;
    const approved: Approved = refused ? { refusal: refused } : await approvalOf(run, read, tools, results);
    const held = repeated ? undefined : resumed?.get(call.id);
    if ('refusal' in approved) {
      held?.decline.abort();
      results.push(approved.refusal);
      continue;
    }
    count.ran += 1;
    // A refused call never reaches `onToolCall`, so the page opens no paragraph for it, and nor does the guard.
    run.watch?.toolCalled();
    const result = await runToolCall(tools.source, call, run,
      { approvalToken: approved.approvalToken, resumed: held?.waited });
    options.guard?.remember([result]);
    results.push(result);
  }
  return results;
}

// The model's answer with the arguments of each call read once (toolArguments.ts), so the conversation keeps the object
// the gate and the tool read.
function withReadArguments(message: AssistantMessage): AssistantMessage {
  if (!message.toolCalls?.length) {
    return message;
  }
  const toolCalls = message.toolCalls.map((call) => (
    { ...call, arguments: answerCallArguments(call.arguments) as ToolCall['arguments'] }
  ));
  return { ...message, toolCalls };
}

// The answer that ends the conversation. Tool calls made when no tool was offered are left out, so the
// conversation ends on the model's text and a provider accepts it as it is.
function concluding(message: AssistantMessage): AssistantMessage {
  return message.toolCalls?.length ? { role: 'assistant', content: message.content } : message;
}

// The result of a waiting call the source does not hold: interrupted for the first call of its id, since the tool may
// have acted, and the repeat's refusal for a later call with the same id, which never ran.
function unheldResults(calls: ToolCall[]): ChatMessage[] {
  const seen = new Set<string>();
  return calls.map((call) => {
    const repeated = seen.has(call.id);
    seen.add(call.id);
    return repeated ? refusalMessage(call, REPEATED_CALL) : interruptedResultOf(call);
  });
}

// The calls the conversation's last answer holds with no result, as a page that loaded while they ran leaves them.
// The source's `resume` says at once which ones it holds: each of those passes the approval gate and gets its result
// from the source. Every other call, and every call when the source has no `resume`, gets the interrupted result with
// no card, since the tool may have acted.
async function answerWaitingCalls(run: ConversationRun,
  catalog: (source: ToolSource) => Promise<ToolDefinition[]>): Promise<void> {
  const { tools, messages } = run.options;
  const waiting = waitingCalls(messages);
  const resumed = tools ? resumeWaiting(tools, waiting, run) : new Map<string, null>();
  const held = waiting.filter((call) => resumed.get(call.id));
  run.added.push(...unheldResults(waiting.filter((call) => !resumed.get(call.id))));
  if (tools && held.length > 0) {
    // The last resume may have stopped the run, and the catalog request starts before untilStopped reads the signal.
    run.signal?.throwIfAborted();
    const definitions = await untilStopped(catalog(tools), run.signal);
    run.added.push(...await answerToolCalls(run, held, { source: tools, definitions }, resumed));
  }
}

// A run takes at least one step, and a whole number of them. Without this check a `maxSteps` of 0, below 0 or NaN ran
// no step and returned no answer, a fraction ran as the next whole number, and Infinity ran with no step limit, so the
// model could call tools without end. Each is refused where the run starts, as an approval card's delay that is not
// above 0 is (approval/approvalPolicy.ts).
function checkMaxSteps(maxSteps: number | undefined): void {
  if (maxSteps !== undefined && !(Number.isInteger(maxSteps) && maxSteps >= 1)) {
    throw new RangeError(`A conversation's maxSteps must be a whole number of 1 or more, and was ${String(maxSteps)}`);
  }
}

// Returns the messages the conversation gained: assistant turns and tool results, ending with
// the final assistant answer.
export async function runConversation(options: ConversationOptions): Promise<ChatMessage[]> {
  // A run stopped before it began resumes no call, runs no allowed call and asks nothing.
  options.signal?.throwIfAborted();
  checkMaxSteps(options.maxSteps);
  const run = startRun(options);
  const { tools } = options;
  // The catalog is read once, at the first step that offers tools. A run of one step never reads it, so
  // a catalog that cannot be read does not stop an answer that could not have used it. The read starts inside an
  // async function, so a `listTools` that throws before it returns a promise fails as the site's tools too; Safari
  // has `Promise.try`, which would do the same, only from 18.2.
  let catalog: Promise<ToolDefinition[]> | undefined;
  const catalogOf = (source: ToolSource) => catalog ??= (async () => source.listTools({ signal: run.signal }))()
    .catch((error: unknown) => {
      throw error instanceof WalletRequestError && error.code ? error : toolsFailed(error);
    });
  await answerWaitingCalls(run, catalogOf);
  if (tools && options.allowedCall) {
    await runAllowedCall(run, tools, options.allowedCall);
  }
  const maxSteps = options.maxSteps ?? DEFAULT_MAX_STEPS;

  for (let step = 0; step < maxSteps; step += 1) {
    // A run stopped once a tool returned, as from `onToolResult`, reads no catalog and asks the model nothing more.
    run.signal?.throwIfAborted();
    // The last step offers no tools, so the model has to conclude.
    const offered = tools && step < maxSteps - 1 ? await untilStopped(catalogOf(tools), run.signal) : undefined;
    const response = await askModel(run, offered);
    refuseCutToolCalls(response);
    const message = withReadArguments(response.message);
    if (!tools || !offered || !message.toolCalls?.length) {
      refuseEmptyAnswer(run, response);
      run.added.push(concluding(message));
      return run.added;
    }
    run.added.push(message);
    run.added.push(...await answerToolCalls(run, message.toolCalls, { source: tools, definitions: offered }));
  }
  return run.added;
}

export function finalAnswer(messages: ChatMessage[]): AssistantMessage | null {
  const last = messages.at(-1);
  return last?.role === 'assistant' ? last : null;
}
