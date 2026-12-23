// The conversation loop and the calls an earlier run left without a result (toolLoop.ts, toolLoopCalls.ts): the loop
// passes the model's call id on every call; a conversation whose last answer holds calls with no result asks the
// source's `resume` for each; a call the source holds passes the approval gate, as any call does, and gets its result
// from the source, running no tool, and a declined one has its task cancelled; a resumed call follows the visitor's
// Stop in a browser without `AbortSignal.any`, such as Safari 17.0 to 17.3; a call the source holds nothing for, and
// every call of a source without `resume`, gets the interrupted result with no card and no run; a run stopped before
// it began asks the source for nothing.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { ConversationApproval } from './approval/approvalGate.ts';
import { createApprovalMemory } from './approval/approvalMemory.ts';
import { createChatGuard } from './guards/chatGuard.ts';
import { runConversation } from './toolLoop.ts';
import type {
  AssistantMessage, ChatMessage, ChatRequest, ProviderSession, ToolCall, ToolCallOptions, ToolResumeOptions,
  ToolSource,
} from './types.ts';

const INTERRUPTED = 'Tool error: This action was interrupted. Its outcome is unknown; check before doing it again.';
const ORDER = { name: 'place_order', description: 'Places an order', inputSchema: { type: 'object' } };
const CALL: ToolCall = { id: 'c1', name: 'place_order', arguments: { sku: 'A1' } };

// A session that gives its answers in turn, then 'Done.', and keeps every request.
function sessionAnswering(...answers: AssistantMessage[]) {
  const requests: ChatRequest[] = [];
  const session: ProviderSession = {
    providerId: 'p',
    model: 'm',
    chat: async (request) => {
      requests.push(request);
      const message: AssistantMessage = answers[requests.length - 1] ?? { role: 'assistant', content: 'Done.' };
      return { message, finishReason: message.toolCalls?.length ? 'toolCalls' : 'stop', model: 'm' };
    },
  };
  return { session, requests };
}

// A source that keeps what each call and each resume received, and that holds the calls of `held` with no `resume`
// at all when `held` is left out.
function shop(held?: string[]) {
  const calls: ToolCallOptions[] = [];
  const resumed: [string, string, ToolResumeOptions][] = [];
  const tools: ToolSource = {
    listTools: async () => [ORDER],
    callTool: async (_name, _args, options = {}) => {
      calls.push(options);
      return 'Order placed';
    },
    ...(held && {
      resume: (name: string, callId: string, options: ToolResumeOptions = {}) => {
        resumed.push([name, callId, options]);
        return held.includes(callId) ? Promise.resolve('Order 7 placed') : null;
      },
    }),
  };
  return { tools, calls, resumed };
}

// The visitor's cards, each answered `answer`.
function cards(answer: 'approve' | 'decline') {
  const shown: unknown[] = [];
  const approval: ConversationApproval = { policy: { mode: 'ask' }, memory: createApprovalMemory(),
    ask: async (request) => {
      shown.push(request);
      return answer;
    } };
  return { approval, shown };
}

// What an earlier page left: the question and the answer whose call has no result.
const left: ChatMessage[] = [
  { role: 'user', content: 'Order A1' }, { role: 'assistant', content: '', toolCalls: [CALL] },
];

const toolResults = (request: ChatRequest) => request.messages.filter(({ role }) => role === 'tool')
  .map(({ content }) => String(content));

test('every call carries the model\'s call id', async () => {
  const { tools, calls } = shop();
  const { session } = sessionAnswering({ role: 'assistant', content: '', toolCalls: [CALL] });
  await runConversation({ session, tools, messages: [{ role: 'user', content: 'Order A1' }] });
  assert.deepEqual(calls.map(({ callId }) => callId), ['c1']);
});

test('a call left without a result passes the gate, and the source resumes it without running the tool', async () => {
  const { tools, calls, resumed } = shop(['c1']);
  const { approval, shown } = cards('approve');
  const { session, requests } = sessionAnswering({ role: 'assistant', content: 'Order 7 is placed.' });
  const added = await runConversation({ session, tools, approval, messages: left });
  assert.equal(shown.length, 1, 'the resumed call shows its card');
  assert.deepEqual(resumed.map(([name, callId]) => [name, callId]), [['place_order', 'c1']]);
  assert.deepEqual(calls, []);
  assert.match(toolResults(requests[0])[0], /Order 7 placed/);
  assert.deepEqual(added.map(({ role }) => role), ['tool', 'assistant']);
});

test('a resumed call the visitor declines has its task cancelled with a Stop and reads the refusal', async () => {
  const { tools, calls, resumed } = shop(['c1']);
  const { approval } = cards('decline');
  const { session, requests } = sessionAnswering({ role: 'assistant', content: 'I left the order.' });
  await runConversation({ session, tools, approval, messages: left });
  assert.deepEqual(calls, []);
  const reason: unknown = resumed[0][2].signal?.reason;
  assert.equal(reason instanceof DOMException && reason.name, 'AbortError');
  assert.doesNotMatch(toolResults(requests[0])[0], /Order 7 placed/);
});

// The chat always passes the visitor's signal (react chatRun.ts), so a page reloaded while a call still waits joins
// it with the decline here; the other tests pass no signal and never reach that join.
test('a call left without a result resumes, and follows the visitor\'s Stop, without AbortSignal.any', async (t) => {
  const native = Object.getOwnPropertyDescriptor(AbortSignal, 'any')!;
  Reflect.deleteProperty(AbortSignal, 'any');
  t.after(() => Object.defineProperty(AbortSignal, 'any', native));
  const { tools, resumed } = shop(['c1']);
  const { approval } = cards('approve');
  const { session } = sessionAnswering({ role: 'assistant', content: 'Order 7 is placed.' });
  const stop = new AbortController();
  const added = await runConversation({ session, tools, approval, messages: left, signal: stop.signal });
  assert.deepEqual(added.map(({ role }) => role), ['tool', 'assistant']);
  stop.abort('Stop');
  assert.equal(resumed[0][2].signal?.reason, 'Stop');
});

test('a call the source holds nothing for gets the interrupted result, with no card and no run', async () => {
  const { tools, calls, resumed } = shop([]);
  const { approval, shown } = cards('approve');
  const { session, requests } = sessionAnswering({ role: 'assistant', content: 'I will check order A1.' });
  await runConversation({ session, tools, approval, messages: left });
  assert.deepEqual({ asked: resumed.length, runs: calls.length, cards: shown.length }, { asked: 1, runs: 0, cards: 0 });
  assert.deepEqual(toolResults(requests[0]), [INTERRUPTED]);
});

test('a source without resume leaves the call to the interrupted result, with no card and no run', async () => {
  const { tools, calls } = shop();
  const { approval, shown } = cards('approve');
  const { session, requests } = sessionAnswering({ role: 'assistant', content: 'I will check order A1.' });
  await runConversation({ session, tools, approval, messages: left });
  assert.deepEqual({ runs: calls.length, cards: shown.length }, { runs: 0, cards: 0 });
  assert.deepEqual(toolResults(requests[0]), [INTERRUPTED]);
});

test('a run stopped before it began asks the source to resume nothing, shows no card and asks no model', async () => {
  const { tools, calls, resumed } = shop(['c1']);
  const { approval, shown } = cards('approve');
  const { session, requests } = sessionAnswering();
  await assert.rejects(runConversation({ session, tools, approval, messages: left, signal: AbortSignal.abort() }),
    { name: 'AbortError' });
  assert.deepEqual({ resumed: resumed.length, runs: calls.length, cards: shown.length, requests: requests.length },
    { resumed: 0, runs: 0, cards: 0, requests: 0 });
});

// The source can stop the run inside resume, before it gives back the wait for the order.
function recoverOrders(stopAt?: string) {
  const stop = new AbortController();
  const started: string[] = [];
  const { session, requests } = sessionAnswering();
  const messages: ChatMessage[] = [
    { role: 'user', content: 'Order both' },
    { role: 'assistant', content: '', toolCalls: [CALL, { ...CALL, id: 'c2', arguments: { sku: 'A2' } }] },
  ];
  const tools: ToolSource = {
    resume: (_name, id) => {
      started.push(id);
      if (id === stopAt) {
        stop.abort();
      }
      return Promise.resolve(`Order ${id}`);
    },
    listTools: async () => { started.push('catalog'); return [ORDER]; },
    callTool: async () => { started.push('tool'); return 'Order placed'; },
  };
  // The guard reads the conversation after the run's first check and before the first resume.
  const guard = stopAt === 'before' ? { ...createChatGuard(), remember: () => stop.abort() } : undefined;
  const run = runConversation({ session, tools, messages, guard, signal: stop.signal,
    onToolCall: (call) => started.push(`call ${call.id}`),
  });
  return { run, started, requests, signal: stop.signal };
}

for (const [when, stopAt, expected] of [
  ['before recovery', 'before', []],
  ['during the first resume', 'c1', ['c1']],
  ['during the last resume', 'c2', ['c1', 'c2']],
] as const) {
  test(`stopping ${when} starts no further resume and reads no catalog`, async () => {
    const { run, started, requests, signal } = recoverOrders(stopAt);
    await assert.rejects(run, (error) => error === signal.reason);
    assert.deepEqual(started, expected, `started: ${started.join(', ')}`);
    assert.equal(requests.length, 0);
  });
}

test('both orders resume before the catalog is read and the model gets their results in order', async () => {
  const { run, started, requests } = recoverOrders();
  await run;
  assert.deepEqual(started, ['c1', 'c2', 'catalog', 'call c1', 'call c2']);
  assert.equal(requests.length, 1);
  assert.deepEqual(toolResults(requests[0]), ['Order c1', 'Order c2']);
});
