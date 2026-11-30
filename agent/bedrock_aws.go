package agent

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"

	"github.com/Autumn-27/norma/llm"
	"github.com/aws/aws-sdk-go-v2/aws"
	v4 "github.com/aws/aws-sdk-go-v2/aws/signer/v4"
	awsconfig "github.com/aws/aws-sdk-go-v2/config"
)

const awsSigV4PlaceholderKey = "aws-sigv4"

var awsRegionPattern = regexp.MustCompile(`^[a-z0-9]+(?:-[a-z0-9]+)+-[0-9]+$`)

// ValidateAWSIdentity validates the non-secret shared-profile selectors used by
// Bedrock. Credential validity is checked lazily by the AWS SDK on the first
// signed request, so an expired SSO login produces the SDK's actionable login
// error in the connection test.
func ValidateAWSIdentity(profile, region string) error {
	profile = strings.TrimSpace(profile)
	region = strings.TrimSpace(region)
	if profile == "" {
		return errors.New("AWS profile is required; run aws sso login --profile <name> first")
	}
	if len(profile) > 128 || strings.ContainsAny(profile, "\r\n\x00") {
		return errors.New("invalid AWS profile name")
	}
	if !awsRegionPattern.MatchString(region) || len(region) > 64 {
		return errors.New("invalid AWS region")
	}
	return nil
}

// configureAWSProvider resolves the selected shared profile, installs a SigV4
// signing transport below the normal quota/recording transport, and returns the
// OpenAI-compatible base URL that Norma should call.
func (c Config) configureAWSProvider(client *http.Client) (string, error) {
	if err := ValidateAWSIdentity(c.AWSProfile, c.AWSRegion); err != nil {
		return "", err
	}
	baseURL, service, host, err := resolveAWSBedrockEndpoint(c.Format, c.AWSRegion, c.BaseURL)
	if err != nil {
		return "", err
	}
	qt, ok := client.Transport.(quotaAwareTransport)
	if !ok {
		return "", errors.New("internal error: Bedrock signing transport is unavailable")
	}
	credentialHTTP := &http.Client{
		Transport: qt.base,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	loaded, err := awsconfig.LoadDefaultConfig(context.Background(),
		awsconfig.WithRegion(strings.TrimSpace(c.AWSRegion)),
		awsconfig.WithSharedConfigProfile(strings.TrimSpace(c.AWSProfile)),
		awsconfig.WithHTTPClient(credentialHTTP),
	)
	if err != nil {
		return "", fmt.Errorf("load AWS profile %q: %w", c.AWSProfile, err)
	}
	endpoint, _ := url.Parse(baseURL)
	qt.base = &awsSigV4Transport{
		base:        qt.base,
		credentials: loaded.Credentials,
		signer:      v4.NewSigner(),
		service:     service,
		region:      strings.TrimSpace(c.AWSRegion),
		host:        host,
		path:        strings.TrimRight(endpoint.EscapedPath(), "/") + "/chat/completions",
		now:         time.Now,
	}
	client.Transport = qt
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return baseURL, nil
}

func resolveAWSBedrockEndpoint(format llm.Format, region, raw string) (baseURL, service, host string, err error) {
	region = strings.TrimSpace(region)
	var allowedPaths map[string]bool
	switch format {
	case FormatBedrock:
		suffix := "amazonaws.com"
		if strings.HasPrefix(region, "cn-") {
			suffix = "amazonaws.com.cn"
		}
		host = "bedrock-runtime." + region + "." + suffix
		service = "bedrock"
		allowedPaths = map[string]bool{"/openai/v1": true}
	case FormatBedrockMantle:
		host = "bedrock-mantle." + region + ".api.aws"
		service = "bedrock-mantle"
		// Most Mantle models use /v1. Some model cards, notably newer OpenAI
		// models, require /openai/v1 instead.
		allowedPaths = map[string]bool{"/v1": true, "/openai/v1": true}
	default:
		return "", "", "", errors.New("unsupported AWS Bedrock format")
	}
	if strings.TrimSpace(raw) == "" {
		defaultPath := "/v1"
		if format == FormatBedrock {
			defaultPath = "/openai/v1"
		}
		raw = "https://" + host + defaultPath
	}
	raw = strings.TrimRight(strings.TrimSuffix(strings.TrimSpace(raw), "/chat/completions"), "/")
	u, parseErr := url.Parse(raw)
	if parseErr != nil || u.Scheme != "https" || !strings.EqualFold(u.Host, host) || u.User != nil || u.RawQuery != "" || u.Fragment != "" || !allowedPaths[u.EscapedPath()] {
		paths := "/openai/v1"
		if format == FormatBedrockMantle {
			paths = "/v1 or /openai/v1"
		}
		return "", "", "", fmt.Errorf("Bedrock base URL must be https://%s followed by %s", host, paths)
	}
	return strings.TrimRight(u.String(), "/"), service, host, nil
}

// awsSigV4Transport signs exactly one configured Bedrock route. Restricting the
// host and path prevents a profile edit or redirect from sending a signed AWS
// request (including its temporary session token) to another destination.
type awsSigV4Transport struct {
	base        http.RoundTripper
	credentials aws.CredentialsProvider
	signer      *v4.Signer
	service     string
	region      string
	host        string
	path        string
	now         func() time.Time
}

func (t *awsSigV4Transport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Scheme != "https" || !strings.EqualFold(req.URL.Host, t.host) || req.URL.EscapedPath() != t.path || req.URL.RawQuery != "" {
		return nil, errors.New("refusing to sign an unexpected Bedrock request destination")
	}
	q := req.Clone(req.Context())
	q.Header = req.Header.Clone()
	q.Header.Del("Authorization")
	q.Header.Del("X-Api-Key")
	q.Header.Del("X-Amz-Date")
	q.Header.Del("X-Amz-Security-Token")

	payloadHash, err := requestPayloadHash(q)
	if err != nil {
		return nil, fmt.Errorf("hash Bedrock request: %w", err)
	}
	creds, err := t.credentials.Retrieve(q.Context())
	if err != nil {
		return nil, fmt.Errorf("retrieve AWS credentials for Bedrock: %w", err)
	}
	now := time.Now
	if t.now != nil {
		now = t.now
	}
	if err := t.signer.SignHTTP(q.Context(), creds, q, payloadHash, t.service, t.region, now().UTC()); err != nil {
		return nil, fmt.Errorf("sign Bedrock request: %w", err)
	}
	return t.base.RoundTrip(q)
}

func requestPayloadHash(req *http.Request) (string, error) {
	h := sha256.New()
	if req.Body == nil {
		return hex.EncodeToString(h.Sum(nil)), nil
	}
	if req.GetBody == nil {
		body, err := io.ReadAll(req.Body)
		if err != nil {
			return "", err
		}
		_ = req.Body.Close()
		req.Body = io.NopCloser(bytes.NewReader(body))
		req.ContentLength = int64(len(body))
		_, _ = h.Write(body)
		return hex.EncodeToString(h.Sum(nil)), nil
	}
	body, err := req.GetBody()
	if err != nil {
		return "", err
	}
	defer body.Close()
	if _, err := io.Copy(h, body); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
