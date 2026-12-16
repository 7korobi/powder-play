// A helper thread of the prototype under Node (ledger record 22). The thread that simulates starts it:
//
//   const memory = new SharedArrayBuffer(MEMORY_BYTES);
//   shareMemory(memory);                                   // before its first createSimulation
//   new Worker(new URL('./helper.mjs', import.meta.url), { workerData: { memory, index: 0 } });
//
// and then lets it work through the handle of a simulation: `simulation.threads.use(1, true)`.
// In a browser the page does the same with the worker it builds from the solver's text (viewer.html).
import { workerData } from 'node:worker_threads';
import { serveHelper } from './mac-apic.mjs';

serveHelper(workerData.memory, workerData.index);
