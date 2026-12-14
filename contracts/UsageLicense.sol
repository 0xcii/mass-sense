// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title UsageLicense — self-serve right to use the on-chain sentiment model.
/// @notice No admin in the loop: anyone claims a license for themselves with
///         `claim()` (gas only), then `activate()` pays for a period of use.
///         Licenses are bound to the wallet and cannot be transferred — this is
///         a right to use, not a speculative asset.
///
///         The model weights are public and always free to read. This contract
///         only decides who gets served by the API, at what price, for how long.
contract UsageLicense {
    bytes4 private constant ERC165_ID = 0x01ffc9a7;
    bytes4 private constant ERC721_ID = 0x80ac58cd;
    bytes4 private constant ERC721_METADATA_ID = 0x5b5e139f;

    string public name;
    string public symbol;
    string public baseURI;

    address public owner;
    address public treasury;

    uint256 public activationFee;   // wei per period
    uint256 public period;          // seconds of use per activation

    uint256 public totalMinted;
    mapping(uint256 => address) public ownerOf;
    mapping(address => uint256) public tokenOf;     // wallet -> tokenId (0 = none)
    mapping(uint256 => uint256) public activeUntil; // tokenId -> unix expiry

    event Transfer(address indexed from, address indexed to, uint256 indexed tokenId);
    event LicenseClaimed(address indexed wallet, uint256 indexed tokenId);
    event Activated(address indexed wallet, uint256 indexed tokenId,
                    uint256 paid, uint256 until);
    event FeeUpdated(uint256 fee, uint256 period);
    event Withdrawn(address indexed to, uint256 amount);
    event OwnershipTransferred(address indexed from, address indexed to);

    error AlreadyClaimed();
    error NotClaimed();
    error NotLicenseOwner();
    error WrongFee(uint256 sent, uint256 required);
    error NotTransferable();
    error NotOwner();
    error ZeroAddress();
    error BadPeriod();

    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner();
        _;
    }

    constructor(
        string memory name_,
        string memory symbol_,
        string memory baseURI_,
        address treasury_,
        uint256 activationFee_,
        uint256 period_
    ) {
        name = name_;
        symbol = symbol_;
        baseURI = baseURI_;
        owner = msg.sender;
        treasury = treasury_ == address(0) ? msg.sender : treasury_;
        activationFee = activationFee_;
        period = period_ == 0 ? 30 days : period_;
    }

    // ---------------------------------------------------------------- claim
    /// @notice Free, permissionless, one per wallet. Costs gas only.
    function claim() external returns (uint256 tokenId) {
        if (tokenOf[msg.sender] != 0) revert AlreadyClaimed();
        tokenId = ++totalMinted;
        tokenOf[msg.sender] = tokenId;
        ownerOf[tokenId] = msg.sender;
        emit Transfer(address(0), msg.sender, tokenId);
        emit LicenseClaimed(msg.sender, tokenId);
    }

    // ---------------------------------------------------------------- activate
    /// @notice Pay for a period of use. Renewing extends from the current expiry
    ///         instead of resetting it, so early renewal never loses time.
    function activate(uint256 tokenId) external payable returns (uint256 until) {
        if (ownerOf[tokenId] != msg.sender) revert NotLicenseOwner();
        if (msg.value != activationFee) revert WrongFee(msg.value, activationFee);

        uint256 base = activeUntil[tokenId] > block.timestamp
            ? activeUntil[tokenId]
            : block.timestamp;
        until = base + period;
        activeUntil[tokenId] = until;
        emit Activated(msg.sender, tokenId, msg.value, until);
    }

    /// @notice Convenience: claim (if needed) and activate in one transaction,
    ///         so a new user needs a single click and a single signature.
    function claimAndActivate() external payable returns (uint256 tokenId) {
        tokenId = tokenOf[msg.sender];
        if (tokenId == 0) {
            tokenId = ++totalMinted;
            tokenOf[msg.sender] = tokenId;
            ownerOf[tokenId] = msg.sender;
            emit Transfer(address(0), msg.sender, tokenId);
            emit LicenseClaimed(msg.sender, tokenId);
        }
        if (msg.value != activationFee) revert WrongFee(msg.value, activationFee);

        uint256 base = activeUntil[tokenId] > block.timestamp
            ? activeUntil[tokenId]
            : block.timestamp;
        uint256 until = base + period;
        activeUntil[tokenId] = until;
        emit Activated(msg.sender, tokenId, msg.value, until);
    }

    // ---------------------------------------------------------------- views
    function isActive(address wallet) external view returns (bool active, uint256 until) {
        uint256 id = tokenOf[wallet];
        until = id == 0 ? 0 : activeUntil[id];
        active = until > block.timestamp;
    }

    function licenseOf(address wallet)
        external
        view
        returns (uint256 tokenId, uint256 until, bool active)
    {
        tokenId = tokenOf[wallet];
        until = tokenId == 0 ? 0 : activeUntil[tokenId];
        active = until > block.timestamp;
    }

    function tokenURI(uint256 tokenId) external view returns (string memory) {
        if (ownerOf[tokenId] == address(0)) revert NotClaimed();
        return string.concat(baseURI, _toString(tokenId));
    }

    function supportsInterface(bytes4 id) external pure returns (bool) {
        return id == ERC165_ID || id == ERC721_ID || id == ERC721_METADATA_ID;
    }

    // ---------------------------------------------------------------- no transfer
    function transferFrom(address, address, uint256) external pure {
        revert NotTransferable();
    }

    function safeTransferFrom(address, address, uint256) external pure {
        revert NotTransferable();
    }

    function safeTransferFrom(address, address, uint256, bytes calldata) external pure {
        revert NotTransferable();
    }

    function approve(address, uint256) external pure {
        revert NotTransferable();
    }

    function setApprovalForAll(address, bool) external pure {
        revert NotTransferable();
    }

    // ---------------------------------------------------------------- admin
    function setFee(uint256 fee, uint256 newPeriod) external onlyOwner {
        if (newPeriod == 0) revert BadPeriod();
        activationFee = fee;
        period = newPeriod;
        emit FeeUpdated(fee, newPeriod);
    }

    function setBaseURI(string calldata uri) external onlyOwner {
        baseURI = uri;
    }

    function setTreasury(address t) external onlyOwner {
        if (t == address(0)) revert ZeroAddress();
        treasury = t;
    }

    function transferOwnership(address n) external onlyOwner {
        if (n == address(0)) revert ZeroAddress();
        emit OwnershipTransferred(owner, n);
        owner = n;
    }

    function withdraw() external onlyOwner {
        uint256 bal = address(this).balance;
        (bool ok, ) = treasury.call{value: bal}("");
        require(ok, "withdraw failed");
        emit Withdrawn(treasury, bal);
    }

    // ---------------------------------------------------------------- utils
    function _toString(uint256 v) internal pure returns (string memory) {
        if (v == 0) return "0";
        uint256 t = v;
        uint256 d;
        while (t != 0) { d++; t /= 10; }
        bytes memory b = new bytes(d);
        while (v != 0) { d--; b[d] = bytes1(uint8(48 + (v % 10))); v /= 10; }
        return string(b);
    }
}
