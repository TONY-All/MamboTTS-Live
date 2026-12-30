//go:build windows

package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Microsoft/go-winio"
	"github.com/mambotts/mambotts-live/backend/internal/ipc"
	"github.com/mambotts/mambotts-live/backend/internal/ipc/pb"
	"strconv"
	"strings"
	"google.golang.org/grpc"
)

const (
	protocolMajor = 1
	protocolMinor = 0
	coreVersion   = "0.3.0-m3"
)

type coreServer struct {
	pb.UnimplementedMamboCoreServer

	sessionID     uint64
	workerExe     string
	packDir       string
	ortDll        string
	extraDllDir   string
	useCUDA       bool
	sampleSteps   int
	cpuThreads    int
	isMock        bool
	audioPipePath string

	mu                sync.Mutex
	state             pb.EngineState
	provider          string
	packID            string
	sampleRate        uint32
	lastErrCode       pb.ErrorCode
	lastErrMsg        string
	audioConfirmed    bool
	cancelledUpToEp   uint64
	workerCmd         *exec.Cmd
	workerConn        *ipc.WorkerConn
	workerPID         uint32
	restartCount      int
	shuttingDown      bool

	audioMu   sync.Mutex
	audioConn net.Conn

	subMu       sync.Mutex
	subscribers map[int]chan *pb.CoreEvent
	nextSubID   int
	eventSeq    atomic.Uint64

	grpcServer *grpc.Server
	shutdownCh chan struct{}
}

func newCoreServer(sessionID uint64, workerExe, packDir, ortDll, extraDllDir, audioPipePath string, useCUDA bool, sampleSteps, cpuThreads int, isMock bool) *coreServer {
	return &coreServer{
		sessionID:     sessionID,
		workerExe:     workerExe,
		packDir:       packDir,
		ortDll:        ortDll,
		extraDllDir:   extraDllDir,
		useCUDA:       useCUDA,
		sampleSteps:   sampleSteps,
		cpuThreads:    cpuThreads,
		isMock:        isMock,
		audioPipePath: audioPipePath,
		state:         pb.EngineState_ENGINE_STATE_UNLOADED,
		sampleRate:    48000,
		subscribers:   make(map[int]chan *pb.CoreEvent),
		shutdownCh:    make(chan struct{}),
	}
}

func (s *coreServer) emit(ev *pb.CoreEvent) {
	ev.EventSeq = s.eventSeq.Add(1)
	ev.SessionId = s.sessionID
	s.subMu.Lock()
	defer s.subMu.Unlock()
	for _, ch := range s.subscribers {
		select {
		case ch <- ev:
		default:
		}
	}
}

func (s *coreServer) checkSession(sid uint64) error {
	if sid != s.sessionID {
		return fmt.Errorf("session mismatch: got %d want %d", sid, s.sessionID)
	}
	return nil
}

func (s *coreServer) ensureWorkerLocked() error {
	if s.workerConn != nil {
		return nil
	}
	pipeName := fmt.Sprintf(`\\.\pipe\mambo-worker-%d-%d`, s.sessionID, time.Now().UnixNano())
	ln, err := winio.ListenPipe(pipeName, &winio.PipeConfig{
		InputBufferSize:  1024 * 1024,
		OutputBufferSize: 1024 * 1024,
	})
	if err != nil {
		return fmt.Errorf("listen worker pipe: %w", err)
	}

	args := []string{"--pipe", pipeName}
	if !s.isMock {
		args = append(args,
			"--pack", s.packDir,
			"--ort-dll", s.ortDll,
			"--extra-dll-dir", s.extraDllDir,
			fmt.Sprintf("--cuda=%v", s.useCUDA),
			fmt.Sprintf("--steps=%d", s.sampleSteps),
			fmt.Sprintf("--cpu-threads=%d", s.cpuThreads),
		)
	}
	cmd := exec.Command(s.workerExe, args...)
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		ln.Close()
		return fmt.Errorf("start worker %s: %w", s.workerExe, err)
	}

	acceptCh := make(chan net.Conn, 1)
	errCh := make(chan error, 1)
	go func() {
		c, e := ln.Accept()
		if e != nil {
			errCh <- e
			return
		}
		acceptCh <- c
	}()

	var rawConn net.Conn
	select {
	case rawConn = <-acceptCh:
		ln.Close()
	case e := <-errCh:
		ln.Close()
		_ = cmd.Process.Kill()
		return fmt.Errorf("accept worker pipe: %w", e)
	case <-time.After(15 * time.Second):
		ln.Close()
		_ = cmd.Process.Kill()
		return errors.New("timed out waiting for worker connection")
	}

	wc := ipc.NewWorkerConn(rawConn)
	s.workerCmd = cmd
	s.workerConn = wc
	s.workerPID = uint32(cmd.Process.Pid)

	go s.readWorkerLoop(wc, cmd)
	return nil
}

func (s *coreServer) readWorkerLoop(wc *ipc.WorkerConn, cmd *exec.Cmd) {
	defer func() {
		wc.Close()
		_ = cmd.Wait()
		s.mu.Lock()
		isCurrent := s.workerConn == wc
		shutting := s.shuttingDown
		if isCurrent {
			s.workerConn = nil
			s.workerCmd = nil
			s.workerPID = 0
		}
		s.mu.Unlock()
		if isCurrent && !shutting {
			s.mu.Lock()
			s.state = pb.EngineState_ENGINE_STATE_FAULT
			s.lastErrCode = pb.ErrorCode_ERROR_CODE_WORKER_EXITED
			s.lastErrMsg = "推理进程意外退出"
			s.mu.Unlock()
			s.emit(&pb.CoreEvent{
				Type:        pb.EventType_EVENT_TYPE_WORKER_FAULT,
				EngineState: pb.EngineState_ENGINE_STATE_FAULT,
				ErrorCode:   pb.ErrorCode_ERROR_CODE_WORKER_EXITED,
				Detail:      "推理进程意外退出",
			})
		}
	}()

	for {
		msgType, payload, err := wc.ReadRaw()
		if err != nil {
			if err != io.EOF {
				slog.Warn("worker pipe read ended", "err", err)
			}
			return
		}
		switch msgType {
		case ipc.MsgWorkerEvt:
			var ev ipc.WorkerEvent
			if err := json.Unmarshal(payload, &ev); err != nil {
				continue
			}
			s.handleWorkerEvent(ev)
		case ipc.MsgWorkerPCM:
			if len(payload) < ipc.PCMHeaderBytes {
				continue
			}
			hdr, err := ipc.DecodePCMHeader(payload[:ipc.PCMHeaderBytes])
			if err != nil {
				continue
			}
			s.mu.Lock()
			stale := hdr.Epoch <= s.cancelledUpToEp
			s.mu.Unlock()
			if stale {
				continue
			}
			hdr.SessionID = s.sessionID
			s.writeAudioFrame(hdr, payload[ipc.PCMHeaderBytes:])
		}
	}
}

func (s *coreServer) handleWorkerEvent(ev ipc.WorkerEvent) {
	switch ev.Event {
	case "ready":
		s.mu.Lock()
		s.state = pb.EngineState_ENGINE_STATE_READY
		s.packID = ev.PackID
		s.provider = ev.Provider
		if ev.SampleRate > 0 {
			s.sampleRate = ev.SampleRate
		}
		s.lastErrCode = pb.ErrorCode_ERROR_CODE_NONE
		s.lastErrMsg = ""
		s.mu.Unlock()
		s.emit(&pb.CoreEvent{
			Type:              pb.EventType_EVENT_TYPE_ENGINE_STATE,
			EngineState:       pb.EngineState_ENGINE_STATE_READY,
			ExecutionProvider: ev.Provider,
			Detail:            ev.PackID,
		})
	case "unloaded":
		s.mu.Lock()
		s.state = pb.EngineState_ENGINE_STATE_UNLOADED
		s.mu.Unlock()
		s.emit(&pb.CoreEvent{
			Type:        pb.EventType_EVENT_TYPE_ENGINE_STATE,
			EngineState: pb.EngineState_ENGINE_STATE_UNLOADED,
		})
	case "synth_started":
		s.mu.Lock()
		s.state = pb.EngineState_ENGINE_STATE_SYNTHESIZING
		s.mu.Unlock()
		s.emit(&pb.CoreEvent{
			Type:              pb.EventType_EVENT_TYPE_SYNTH_STARTED,
			Epoch:             ev.Epoch,
			MessageId:         ev.MessageID,
			Attempt:           ev.Attempt,
			EngineState:       pb.EngineState_ENGINE_STATE_SYNTHESIZING,
			ExecutionProvider: ev.Provider,
		})
	case "synth_done":
		s.mu.Lock()
		s.state = pb.EngineState_ENGINE_STATE_READY
		s.mu.Unlock()
		s.emit(&pb.CoreEvent{
			Type:              pb.EventType_EVENT_TYPE_SYNTH_COMPLETED,
			Epoch:             ev.Epoch,
			MessageId:         ev.MessageID,
			Attempt:           ev.Attempt,
			EngineState:       pb.EngineState_ENGINE_STATE_READY,
			TotalSamples:      ev.TotalSamples,
			FirstChunkMs:      ev.FirstChunkMs,
			TotalSynthMs:      ev.TotalSynthMs,
			ExecutionProvider: ev.Provider,
		})
	case "synth_cancelled":
		s.mu.Lock()
		s.state = pb.EngineState_ENGINE_STATE_READY
		s.mu.Unlock()
		s.emit(&pb.CoreEvent{
			Type:        pb.EventType_EVENT_TYPE_SYNTH_CANCELLED,
			Epoch:       ev.Epoch,
			MessageId:   ev.MessageID,
			Attempt:     ev.Attempt,
			EngineState: pb.EngineState_ENGINE_STATE_READY,
		})
	case "synth_error":
		ec := pb.ErrorCode(ev.ErrorCode)
		s.mu.Lock()
		if ec == pb.ErrorCode_ERROR_CODE_GPU_OOM || ec == pb.ErrorCode_ERROR_CODE_MODEL_INVALID {
			s.state = pb.EngineState_ENGINE_STATE_FAULT
		} else {
			s.state = pb.EngineState_ENGINE_STATE_READY
		}
		s.lastErrCode = ec
		s.lastErrMsg = ev.Detail
		st := s.state
		s.mu.Unlock()
		s.emit(&pb.CoreEvent{
			Type:        pb.EventType_EVENT_TYPE_SYNTH_FAILED,
			Epoch:       ev.Epoch,
			MessageId:   ev.MessageID,
			Attempt:     ev.Attempt,
			EngineState: st,
			ErrorCode:   ec,
			Detail:      ev.Detail,
		})
	}
}

func (s *coreServer) writeAudioFrame(hdr ipc.PCMFrameHeader, payload []byte) {
	s.audioMu.Lock()
	defer s.audioMu.Unlock()
	if s.audioConn == nil {
		return
	}
	if err := ipc.WritePCMFrame(s.audioConn, hdr, payload); err != nil {
		slog.Warn("audio pipe write failed", "err", err)
		_ = s.audioConn.Close()
		s.audioConn = nil
	}
}

func (s *coreServer) acceptAudioLoop(ln net.Listener) {
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		s.audioMu.Lock()
		if s.audioConn != nil {
			_ = s.audioConn.Close()
		}
		s.audioConn = c
		// Send OPEN_STREAM marker immediately
		_ = ipc.WritePCMFrame(c, ipc.PCMFrameHeader{
			Flags:     ipc.PCMFlagOpenStream,
			FormatID:  ipc.PCMFormatFloat32Mono48k,
			SessionID: s.sessionID,
		}, nil)
		s.audioMu.Unlock()
	}
}

// ---- gRPC Methods ----

func (s *coreServer) Handshake(ctx context.Context, req *pb.HandshakeRequest) (*pb.HandshakeResponse, error) {
	if req.ProtocolMajor != protocolMajor {
		return &pb.HandshakeResponse{
			Ok:            false,
			ErrorCode:     pb.ErrorCode_ERROR_CODE_VERSION_MISMATCH,
			ErrorMessage:  fmt.Sprintf("protocol major mismatch: client=%d core=%d", req.ProtocolMajor, protocolMajor),
			ProtocolMajor: protocolMajor,
			ProtocolMinor: protocolMinor,
		}, nil
	}
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.HandshakeResponse{
			Ok:           false,
			ErrorCode:    pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH,
			ErrorMessage: err.Error(),
		}, nil
	}
	s.mu.Lock()
	st := s.state
	prov := s.provider
	pack := s.packID
	sr := s.sampleRate
	s.mu.Unlock()
	return &pb.HandshakeResponse{
		Ok:                true,
		ProtocolMajor:     protocolMajor,
		ProtocolMinor:     protocolMinor,
		CoreVersion:       coreVersion,
		ModelPackId:       pack,
		ExecutionProvider: prov,
		EngineState:       st,
		AudioFormat: &pb.AudioFormat{
			FormatId:       uint32(ipc.PCMFormatFloat32Mono48k),
			SampleRate:     sr,
			Channels:       1,
			BytesPerSample: 4,
			IsFloat:        true,
		},
	}, nil
}

func (s *coreServer) ConfirmAudioStream(ctx context.Context, req *pb.ConfirmAudioStreamRequest) (*pb.ConfirmAudioStreamResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.ConfirmAudioStreamResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	s.mu.Lock()
	s.audioConfirmed = true
	s.mu.Unlock()
	return &pb.ConfirmAudioStreamResponse{Ok: true}, nil
}

func queryVramMB() (used, total uint64) {
	out, err := exec.Command("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, 0
	}
	parts := strings.Split(strings.TrimSpace(string(out)), ",")
	if len(parts) >= 2 {
		used, _ = strconv.ParseUint(strings.TrimSpace(parts[0]), 10, 64)
		total, _ = strconv.ParseUint(strings.TrimSpace(parts[1]), 10, 64)
	}
	return used, total
}

func (s *coreServer) GetStatus(ctx context.Context, req *pb.GetStatusRequest) (*pb.StatusResponse, error) {
	vUsed, vTotal := queryVramMB()
	s.mu.Lock()
	defer s.mu.Unlock()
	return &pb.StatusResponse{
		EngineState:       s.state,
		ExecutionProvider: s.provider,
		ModelPackId:       s.packID,
		WorkerPid:         s.workerPID,
		CorePid:           uint32(os.Getpid()),
		VramUsedMb:        vUsed,
		VramTotalMb:       vTotal,
		LastErrorCode:     s.lastErrCode,
		LastErrorMessage:  s.lastErrMsg,
	}, nil
}

func (s *coreServer) Warmup(ctx context.Context, req *pb.WarmupRequest) (*pb.OperationResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	s.mu.Lock()
	if err := s.ensureWorkerLocked(); err != nil {
		s.state = pb.EngineState_ENGINE_STATE_FAULT
		s.lastErrCode = pb.ErrorCode_ERROR_CODE_WORKER_EXITED
		s.lastErrMsg = err.Error()
		s.mu.Unlock()
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_WORKER_EXITED, ErrorMessage: err.Error()}, nil
	}
	s.state = pb.EngineState_ENGINE_STATE_WARMING_UP
	wc := s.workerConn
	s.mu.Unlock()

	s.emit(&pb.CoreEvent{Type: pb.EventType_EVENT_TYPE_ENGINE_STATE, EngineState: pb.EngineState_ENGINE_STATE_WARMING_UP})
	if err := wc.SendCommand(ipc.WorkerCommand{Cmd: "warmup"}); err != nil {
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_IPC_BROKEN, ErrorMessage: err.Error()}, nil
	}
	return &pb.OperationResponse{Ok: true}, nil
}

func (s *coreServer) Unload(ctx context.Context, req *pb.UnloadRequest) (*pb.OperationResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	s.mu.Lock()
	wc := s.workerConn
	s.mu.Unlock()
	if wc != nil {
		_ = wc.SendCommand(ipc.WorkerCommand{Cmd: "unload"})
	}
	return &pb.OperationResponse{Ok: true}, nil
}

func (s *coreServer) Synthesize(ctx context.Context, req *pb.SynthesizeRequest) (*pb.SynthesizeResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.SynthesizeResponse{Accepted: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	if req.Text == "" {
		return &pb.SynthesizeResponse{Accepted: false, ErrorCode: pb.ErrorCode_ERROR_CODE_INVALID_ARGUMENT, ErrorMessage: "empty text"}, nil
	}
	s.mu.Lock()
	if err := s.ensureWorkerLocked(); err != nil {
		s.mu.Unlock()
		return &pb.SynthesizeResponse{Accepted: false, ErrorCode: pb.ErrorCode_ERROR_CODE_WORKER_EXITED, ErrorMessage: err.Error()}, nil
	}
	wc := s.workerConn
	s.mu.Unlock()

	speed := req.Speed
	if speed <= 0 {
		speed = 1.0
	}
	err := wc.SendCommand(ipc.WorkerCommand{
		Cmd:       "synthesize",
		Epoch:     req.Epoch,
		MessageID: req.MessageId,
		Attempt:   req.Attempt,
		Text:      req.Text,
		Speed:     speed,
	})
	if err != nil {
		return &pb.SynthesizeResponse{Accepted: false, ErrorCode: pb.ErrorCode_ERROR_CODE_IPC_BROKEN, ErrorMessage: err.Error()}, nil
	}
	return &pb.SynthesizeResponse{Accepted: true}, nil
}

func (s *coreServer) Cancel(ctx context.Context, req *pb.CancelRequest) (*pb.OperationResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	s.mu.Lock()
	wc := s.workerConn
	s.mu.Unlock()
	if wc != nil {
		_ = wc.SendCommand(ipc.WorkerCommand{Cmd: "cancel", MessageID: req.MessageId, Attempt: req.Attempt})
	}
	return &pb.OperationResponse{Ok: true}, nil
}

func (s *coreServer) CancelAll(ctx context.Context, req *pb.CancelAllRequest) (*pb.OperationResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	s.mu.Lock()
	if req.UpToEpoch > s.cancelledUpToEp {
		s.cancelledUpToEp = req.UpToEpoch
	}
	wc := s.workerConn
	s.mu.Unlock()
	if wc != nil {
		_ = wc.SendCommand(ipc.WorkerCommand{Cmd: "cancel_all", Epoch: req.UpToEpoch})
	}
	return &pb.OperationResponse{Ok: true}, nil
}

func (s *coreServer) SubscribeEvents(req *pb.SubscribeEventsRequest, stream pb.MamboCore_SubscribeEventsServer) error {
	if err := s.checkSession(req.SessionId); err != nil {
		return err
	}
	ch := make(chan *pb.CoreEvent, 64)
	s.subMu.Lock()
	id := s.nextSubID
	s.nextSubID++
	s.subscribers[id] = ch
	s.subMu.Unlock()
	defer func() {
		s.subMu.Lock()
		delete(s.subscribers, id)
		s.subMu.Unlock()
	}()

	for {
		select {
		case <-stream.Context().Done():
			return nil
		case <-s.shutdownCh:
			return nil
		case ev := <-ch:
			if err := stream.Send(ev); err != nil {
				return err
			}
		}
	}
}

func (s *coreServer) Shutdown(ctx context.Context, req *pb.ShutdownRequest) (*pb.OperationResponse, error) {
	if err := s.checkSession(req.SessionId); err != nil {
		return &pb.OperationResponse{Ok: false, ErrorCode: pb.ErrorCode_ERROR_CODE_SESSION_MISMATCH, ErrorMessage: err.Error()}, nil
	}
	go s.stopAll()
	return &pb.OperationResponse{Ok: true}, nil
}

func (s *coreServer) stopAll() {
	s.mu.Lock()
	if s.shuttingDown {
		s.mu.Unlock()
		return
	}
	s.shuttingDown = true
	wc := s.workerConn
	cmd := s.workerCmd
	s.mu.Unlock()

	if wc != nil {
		_ = wc.SendCommand(ipc.WorkerCommand{Cmd: "shutdown"})
		time.Sleep(150 * time.Millisecond)
		_ = wc.Close()
	}
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
	close(s.shutdownCh)
	if s.grpcServer != nil {
		s.grpcServer.Stop()
	}
}

func main() {
	sessionID := flag.Uint64("session", 1, "unique session id")
	controlPipe := flag.String("control-pipe", `\\.\pipe\mambo-ctrl-1`, "gRPC control named pipe")
	audioPipe := flag.String("audio-pipe", `\\.\pipe\mambo-audio-1`, "binary PCM audio named pipe")
	workerExe := flag.String("worker", "", "path to MamboWorker.exe (defaults to sibling)")
	packDir := flag.String("pack", "", "model pack directory")
	ortDll := flag.String("ort-dll", "", "onnxruntime.dll path")
	extraDllDir := flag.String("extra-dll-dir", "", "CUDA/cuDNN DLL directory")
	useCUDA := flag.Bool("cuda", true, "use CUDA")
	sampleSteps := flag.Int("steps", 32, "CFM sample steps")
	cpuThreads := flag.Int("cpu-threads", 0, "CPU intra-op threads (0 = auto)")
	mock := flag.Bool("mock", false, "use MamboMockWorker.exe instead of real worker")
	flag.Parse()

	if *workerExe == "" {
		exeDir, _ := os.Executable()
		base := filepath.Dir(exeDir)
		if *mock {
			*workerExe = filepath.Join(base, "MamboMockWorker.exe")
		} else {
			*workerExe = filepath.Join(base, "MamboWorker.exe")
		}
	}

	ctrlLn, err := winio.ListenPipe(*controlPipe, &winio.PipeConfig{
		InputBufferSize:  65536,
		OutputBufferSize: 65536,
	})
	if err != nil {
		slog.Error("listen control pipe failed", "pipe", *controlPipe, "err", err)
		os.Exit(1)
	}
	defer ctrlLn.Close()

	audioLn, err := winio.ListenPipe(*audioPipe, &winio.PipeConfig{
		InputBufferSize:  65536,
		OutputBufferSize: 1024 * 1024,
	})
	if err != nil {
		slog.Error("listen audio pipe failed", "pipe", *audioPipe, "err", err)
		os.Exit(1)
	}
	defer audioLn.Close()

	srv := newCoreServer(*sessionID, *workerExe, *packDir, *ortDll, *extraDllDir, *audioPipe, *useCUDA, *sampleSteps, *cpuThreads, *mock)
	go srv.acceptAudioLoop(audioLn)

	gs := grpc.NewServer()
	srv.grpcServer = gs
	pb.RegisterMamboCoreServer(gs, srv)

	slog.Info("MamboCore listening", "control", *controlPipe, "audio", *audioPipe, "session", *sessionID)
	if err := gs.Serve(ctrlLn); err != nil {
		slog.Info("MamboCore stopped", "err", err)
	}
}

