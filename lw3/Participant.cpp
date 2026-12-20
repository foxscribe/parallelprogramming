#include "Participant.h"

Participant::Participant(std::string name, Bank &bank, const AccountId account, const Money initialCash)
    : m_name(std::move(name)), m_bank(bank), m_account(account), m_wallet(initialCash) {
}

const std::string &Participant::GetName() const {
    return m_name;
}

AccountId Participant::GetAccount() const {
    return m_account;
}

Wallet &Participant::GetWallet() {
    return m_wallet;
}

Money Participant::GetWalletBalance() const {
    return m_wallet.GetBalance();
}