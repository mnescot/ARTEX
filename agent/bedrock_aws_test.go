package agent

import (
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	v4 "github.com/aws/aws-sdk-go-v2/aws/signer/v4"
	"github.com/aws/aws-sdk-go-v2/credentials"
)

func TestResolveAWSBedrockEndpoint(t *testing.T) {
	tests := []struct {
		name, format, region, raw, base, service, host string
	}{
		{
			name: "runtime default", format: "bedrock", region: "us-west-2",
			base: "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1", service: "bedrock", host: "bedrock-runtime.us-west-2.amazonaws.com",
		},
		{
			name: "runtime full endpoint", format: "bedrock", region: "us-east-1",
			raw:  "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions",
			base: "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1", service: "bedrock", host: "bedrock-runtime.us-east-1.amazonaws.com",
		},
		{
			name: "mantle default", format: "bedrock-mantle", region: "us-east-1",
			base: "https://bedrock-mantle.us-east-1.api.aws/v1", service: "bedrock-mantle", host: "bedrock-mantle.us-east-1.api.aws",
		},
		{
			name: "mantle openai route", format: "bedrock-mantle", region: "us-east-1",
			raw:  "https://bedrock-mantle.us-east-1.api.aws/openai/v1",
			base: "https://bedrock-mantle.us-east-1.api.aws/openai/v1", service: "bedrock-mantle", host: "bedrock-mantle.us-east-1.api.aws",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := ConfigFrom(tc.format, "model", tc.raw, "", "")
			base, service, host, err := resolveAWSBedrockEndpoint(cfg.Format, tc.region, cfg.BaseURL)
			if err != nil {
				t.Fatal(err)
			}
			if base != tc.base || service != tc.service || host != tc.host {
				t.Fatalf("got base=%q service=%q host=%q", base, service, host)
			}
		})
	}
}

func TestResolveAWSBedrockEndpointRefusesCredentialRedirects(t *testing.T) {
	for _, raw := range []string{
		"https://attacker.example/openai/v1",
		"http://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
		"https://user:pass@bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
		"https://bedrock-runtime.us-east-1.amazonaws.com/model/x/invoke",
	} {
		if _, _, _, err := resolveAWSBedrockEndpoint(FormatBedrock, "us-east-1", raw); err == nil {
			t.Errorf("accepted unsafe endpoint %q", raw)
		}
	}
}

func TestAWSSigV4TransportSignsWithTemporaryProfileCredentials(t *testing.T) {
	var sent *http.Request
	base := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		sent = req
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{}`)), Request: req}, nil
	})
	transport := &awsSigV4Transport{
		base: base,
		credentials: aws.NewCredentialsCache(credentials.NewStaticCredentialsProvider(
			"AKIDEXAMPLE", "secret-example", "session-example",
		)),
		signer:  v4.NewSigner(),
		service: "bedrock-mantle",
		region:  "us-east-1",
		host:    "bedrock-mantle.us-east-1.api.aws",
		path:    "/v1/chat/completions",
		now:     func() time.Time { return time.Date(2026, 11, 30, 20, 0, 0, 0, time.UTC) },
	}
	req, err := http.NewRequest(http.MethodPost, "https://bedrock-mantle.us-east-1.api.aws/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+awsSigV4PlaceholderKey)
	if _, err := transport.RoundTrip(req); err != nil {
		t.Fatal(err)
	}
	if sent == nil {
		t.Fatal("request was not sent")
	}
	auth := sent.Header.Get("Authorization")
	if !strings.HasPrefix(auth, "AWS4-HMAC-SHA256 ") || !strings.Contains(auth, "/us-east-1/bedrock-mantle/aws4_request") {
		t.Fatalf("unexpected SigV4 Authorization header: %q", auth)
	}
	if strings.Contains(auth, awsSigV4PlaceholderKey) {
		t.Fatal("placeholder bearer credential reached the wire")
	}
	if got := sent.Header.Get("X-Amz-Security-Token"); got != "session-example" {
		t.Fatalf("session token=%q", got)
	}
}

func TestAWSSigV4TransportRefusesUnexpectedDestination(t *testing.T) {
	called := false
	transport := &awsSigV4Transport{
		base: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			called = true
			return nil, nil
		}),
		credentials: credentials.NewStaticCredentialsProvider("key", "secret", ""),
		signer:      v4.NewSigner(), service: "bedrock", region: "us-east-1",
		host: "bedrock-runtime.us-east-1.amazonaws.com", path: "/openai/v1/chat/completions",
	}
	req, _ := http.NewRequest(http.MethodPost, "https://example.com/openai/v1/chat/completions", strings.NewReader(`{}`))
	if _, err := transport.RoundTrip(req); err == nil {
		t.Fatal("unexpected destination was accepted")
	}
	if called {
		t.Fatal("refused request reached the base transport")
	}
}
