//go:build windows

package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/Microsoft/go-winio"
	"github.com/mambotts/mambotts-live/backend/internal/inference"
	"github.com/mambotts/mambotts-live/backend/internal/ipc"
	"github.com/mambotts/mambotts-live/backend/internal/ipc/pb"
)

type synthTask struct {
	cmd    ipc.WorkerCommand
	ctx    context.Context
	cancel context.CancelFunc
}

func main() {
	pipePath := flag.String("pipe", "", "private named pipe path")
	packDir := flag.String("pack", "", "model pack directory")
	ortDll := flag.String("ort-dll", "", "onnxruntime.dll path")
	extraDllDir := flag.String("extra-dll-dir", "", "CUDA/cuDNN DLL directory")
	useCUDA := flag.Bool("cuda", true, "use CUDA execution provider")
	sampleSteps := flag.Int("steps", 32, "CFM sample steps")
	cpuThreads := flag.Int("cpu-threads", 0, "CPU intra-op threads (0 = auto)")
	flag.Parse()

	if *pipePath == "" {
		slog.Error("missing --pipe")
		os.Exit(2)
	}

	timeout := 10 * time.Second
	rawConn, err := winio.DialPipe(*pipePath, &timeout)
	if err != nil {
		slog.Error("dial worker pipe failed", "err", err)
		os.Exit(1)
	}
	conn := ipc.NewWorkerConn(rawConn)
	defer conn.Close()

	var (
		engMu     sync.Mutex
		eng       *inference.Engine
		taskMu    sync.Mutex
		curTask   *synthTask
		taskQueue = make(chan *synthTask, 8)
		shutdown  = make(chan struct{})
	)

	ensureEngine := func() (*inference.Engine, error) {
		engMu.Lock()
		defer engMu.Unlock()
		if eng != nil {
			return eng, nil
		}
		e, err := inference.NewEngine(inference.Config{
			PackDir:     *packDir,
			ORTDllPath:  *ortDll,
			ExtraDllDir: *extraDllDir,
			UseCUDA:     *useCUDA,
			SampleSteps: *sampleSteps,
			CPUThreads:  *cpuThreads,
		})
		if err != nil {
			return nil, err
		}
		eng = e
		return eng, nil
	}

	// Worker synthesis goroutine
	go func() {
		for {
			select {
			case <-shutdown:
				return
			case task := <-taskQueue:
				if task.ctx.Err() != nil {
					_ = conn.SendEvent(ipc.WorkerEvent{
						Event:     "synth_cancelled",
						Epoch:     task.cmd.Epoch,
						MessageID: task.cmd.MessageID,
						Attempt:   task.cmd.Attempt,
					})
					continue
				}
				e, err := ensureEngine()
				if err != nil {
					code := int32(pb.ErrorCode_ERROR_CODE_MODEL_INVALID)
					if isOOM(err) {
						code = int32(pb.ErrorCode_ERROR_CODE_GPU_OOM)
					}
					_ = conn.SendEvent(ipc.WorkerEvent{
						Event:     "synth_error",
						Epoch:     task.cmd.Epoch,
						MessageID: task.cmd.MessageID,
						Attempt:   task.cmd.Attempt,
						ErrorCode: code,
						Detail:    err.Error(),
					})
					continue
				}

				_ = conn.SendEvent(ipc.WorkerEvent{
					Event:     "synth_started",
					Epoch:     task.cmd.Epoch,
					MessageID: task.cmd.MessageID,
					Attempt:   task.cmd.Attempt,
					Provider:  e.ExecutionProvider(),
				})

				start := time.Now()
				var firstChunkMs float64
				var seq uint32
				const chunkSamples = 12000 // 250ms per PCM frame at 48kHz

				totalSamples, err := e.Synthesize(task.ctx, task.cmd.Text, task.cmd.Speed, 0, func(pcm []float32, firstSample uint64) error {
					if firstChunkMs == 0 {
						firstChunkMs = float64(time.Since(start).Microseconds()) / 1000.0
					}
					for off := 0; off < len(pcm); off += chunkSamples {
						if task.ctx.Err() != nil {
							return task.ctx.Err()
						}
						end := off + chunkSamples
						if end > len(pcm) {
							end = len(pcm)
						}
						sub := pcm[off:end]
						flags := ipc.PCMFlagData
						if seq == 0 {
							flags |= ipc.PCMFlagTaskStart
						}
						h := ipc.PCMFrameHeader{
							Flags:       flags,
							FormatID:    ipc.PCMFormatFloat32Mono48k,
							Epoch:       task.cmd.Epoch,
							MessageID:   task.cmd.MessageID,
							Attempt:     task.cmd.Attempt,
							Sequence:    seq,
							FirstSample: firstSample + uint64(off),
							SampleCount: uint32(len(sub)),
						}
						if err := conn.SendPCM(h, ipc.Float32ToBytes(sub)); err != nil {
							return err
						}
						seq++
					}
					return nil
				})

				if err != nil {
					if task.ctx.Err() != nil {
						_ = conn.SendEvent(ipc.WorkerEvent{
							Event:     "synth_cancelled",
							Epoch:     task.cmd.Epoch,
							MessageID: task.cmd.MessageID,
							Attempt:   task.cmd.Attempt,
						})
					} else {
						code := int32(pb.ErrorCode_ERROR_CODE_INTERNAL)
						if isOOM(err) {
							code = int32(pb.ErrorCode_ERROR_CODE_GPU_OOM)
						}
						_ = conn.SendEvent(ipc.WorkerEvent{
							Event:     "synth_error",
							Epoch:     task.cmd.Epoch,
							MessageID: task.cmd.MessageID,
							Attempt:   task.cmd.Attempt,
							ErrorCode: code,
							Detail:    err.Error(),
						})
					}
					continue
				}

				// Send explicit TASK_END empty frame
				endHdr := ipc.PCMFrameHeader{
					Flags:       ipc.PCMFlagTaskEnd,
					FormatID:    ipc.PCMFormatFloat32Mono48k,
					Epoch:       task.cmd.Epoch,
					MessageID:   task.cmd.MessageID,
					Attempt:     task.cmd.Attempt,
					Sequence:    seq,
					FirstSample: totalSamples,
					SampleCount: 0,
				}
				_ = conn.SendPCM(endHdr, nil)
				_ = conn.SendEvent(ipc.WorkerEvent{
					Event:        "synth_done",
					Epoch:        task.cmd.Epoch,
					MessageID:    task.cmd.MessageID,
					Attempt:      task.cmd.Attempt,
					TotalSamples: totalSamples,
					FirstChunkMs: firstChunkMs,
					TotalSynthMs: float64(time.Since(start).Microseconds()) / 1000.0,
					Provider:     e.ExecutionProvider(),
				})
			}
		}
	}()

	// Command read loop
	for {
		msgType, payload, err := conn.ReadRaw()
		if err != nil {
			break
		}
		if msgType != ipc.MsgWorkerCmd {
			continue
		}
		var cmd ipc.WorkerCommand
		if err := json.Unmarshal(payload, &cmd); err != nil {
			continue
		}
		switch cmd.Cmd {
		case "warmup":
			go func() {
				e, err := ensureEngine()
				if err != nil {
					code := int32(pb.ErrorCode_ERROR_CODE_MODEL_INVALID)
					if isOOM(err) {
						code = int32(pb.ErrorCode_ERROR_CODE_GPU_OOM)
					}
					_ = conn.SendEvent(ipc.WorkerEvent{Event: "synth_error", ErrorCode: code, Detail: fmt.Sprintf("warmup: %v", err)})
					return
				}
				_ = conn.SendEvent(ipc.WorkerEvent{
					Event:      "ready",
					PackID:     e.PackID(),
					Provider:   e.ExecutionProvider(),
					SampleRate: uint32(e.SampleRate()),
				})
			}()
		case "synthesize":
			ctx, cancel := context.WithCancel(context.Background())
			t := &synthTask{cmd: cmd, ctx: ctx, cancel: cancel}
			taskMu.Lock()
			curTask = t
			taskMu.Unlock()
			taskQueue <- t
		case "cancel":
			taskMu.Lock()
			if curTask != nil && curTask.cmd.MessageID == cmd.MessageID && curTask.cmd.Attempt == cmd.Attempt {
				curTask.cancel()
			}
			taskMu.Unlock()
		case "cancel_all":
			taskMu.Lock()
			if curTask != nil && curTask.cmd.Epoch <= cmd.Epoch {
				curTask.cancel()
			}
			taskMu.Unlock()
		case "unload":
			engMu.Lock()
			if eng != nil {
				eng.Close()
				eng = nil
			}
			engMu.Unlock()
			_ = conn.SendEvent(ipc.WorkerEvent{Event: "unloaded"})
		case "shutdown":
			close(shutdown)
			engMu.Lock()
			if eng != nil {
				eng.Close()
				eng = nil
			}
			engMu.Unlock()
			return
		}
	}
}

func isOOM(err error) bool {
	if err == nil {
		return false
	}
	s := strings.ToLower(err.Error())
	return strings.Contains(s, "out of memory") || strings.Contains(s, "bfc_arena") || strings.Contains(s, "cuda error 2")
}
