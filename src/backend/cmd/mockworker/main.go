//go:build windows

package main

import (
	"context"
	"encoding/json"
	"flag"
	"math"
	"os"
	"sync"
	"time"

	"github.com/Microsoft/go-winio"
	"github.com/mambotts/mambotts-live/backend/internal/ipc"
)

func main() {
	pipePath := flag.String("pipe", "", "private named pipe path")
	flag.Parse()
	if *pipePath == "" {
		os.Exit(2)
	}
	timeout := 10 * time.Second
	rawConn, err := winio.DialPipe(*pipePath, &timeout)
	if err != nil {
		os.Exit(1)
	}
	conn := ipc.NewWorkerConn(rawConn)
	defer conn.Close()

	var (
		mu      sync.Mutex
		cancelF context.CancelFunc
	)

	for {
		msgType, payload, err := conn.ReadRaw()
		if err != nil {
			return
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
			_ = conn.SendEvent(ipc.WorkerEvent{
				Event:      "ready",
				PackID:     "mock-worker-v1",
				Provider:   "MockWorker (440Hz sine)",
				SampleRate: 48000,
			})
		case "synthesize":
			ctx, cancel := context.WithCancel(context.Background())
			mu.Lock()
			cancelF = cancel
			mu.Unlock()
			go func(c ipc.WorkerCommand) {
				_ = conn.SendEvent(ipc.WorkerEvent{Event: "synth_started", Epoch: c.Epoch, MessageID: c.MessageID, Attempt: c.Attempt, Provider: "MockWorker"})
				start := time.Now()
				const sr = 48000
				const total = 48000 // 1 second
				const chunk = 12000
				var seq uint32
				for off := 0; off < total; off += chunk {
					if ctx.Err() != nil {
						_ = conn.SendEvent(ipc.WorkerEvent{Event: "synth_cancelled", Epoch: c.Epoch, MessageID: c.MessageID, Attempt: c.Attempt})
						return
					}
					pcm := make([]float32, chunk)
					for i := 0; i < chunk; i++ {
						t := float64(off+i) / float64(sr)
						pcm[i] = float32(0.15 * math.Sin(2*math.Pi*440.0*t))
					}
					flags := ipc.PCMFlagData
					if seq == 0 {
						flags |= ipc.PCMFlagTaskStart
					}
					_ = conn.SendPCM(ipc.PCMFrameHeader{
						Flags:       flags,
						FormatID:    ipc.PCMFormatFloat32Mono48k,
						Epoch:       c.Epoch,
						MessageID:   c.MessageID,
						Attempt:     c.Attempt,
						Sequence:    seq,
						FirstSample: uint64(off),
						SampleCount: uint32(chunk),
					}, ipc.Float32ToBytes(pcm))
					seq++
					time.Sleep(40 * time.Millisecond)
				}
				_ = conn.SendPCM(ipc.PCMFrameHeader{
					Flags:       ipc.PCMFlagTaskEnd,
					FormatID:    ipc.PCMFormatFloat32Mono48k,
					Epoch:       c.Epoch,
					MessageID:   c.MessageID,
					Attempt:     c.Attempt,
					Sequence:    seq,
					FirstSample: total,
					SampleCount: 0,
				}, nil)
				_ = conn.SendEvent(ipc.WorkerEvent{
					Event:        "synth_done",
					Epoch:        c.Epoch,
					MessageID:    c.MessageID,
					Attempt:      c.Attempt,
					TotalSamples: total,
					FirstChunkMs: 5.0,
					TotalSynthMs: float64(time.Since(start).Microseconds()) / 1000.0,
					Provider:     "MockWorker",
				})
			}(cmd)
		case "cancel", "cancel_all":
			mu.Lock()
			if cancelF != nil {
				cancelF()
			}
			mu.Unlock()
		case "unload":
			_ = conn.SendEvent(ipc.WorkerEvent{Event: "unloaded"})
		case "shutdown":
			return
		}
	}
}
